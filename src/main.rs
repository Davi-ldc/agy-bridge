//! CLI for agy-bridge: start | stop | restart | status | logs | run

use std::env;
use std::fs::{self, OpenOptions};
use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use agy_bridge::config::{Config, ensure_private_dir, format_host_for_url, write_private_file};
use agy_bridge::server::BridgeServer;

fn is_bridge_process(pid: i32) -> bool {
    if pid <= 0 || pid == std::process::id() as i32 {
        return false;
    }
    let alive = unsafe { libc::kill(pid, 0) == 0 };
    if !alive {
        return false;
    }
    let Ok(out) = Command::new("/bin/ps")
        .args(["-p", &pid.to_string(), "-o", "command="])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
    else {
        return false;
    };
    let cmd = String::from_utf8_lossy(&out.stdout);
    let tokens: Vec<&str> = cmd.split_whitespace().collect();
    if tokens.is_empty() {
        return false;
    }
    let exe_name = Path::new(tokens[0])
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("");
    let has_run_arg = tokens.iter().skip(1).any(|&t| t == "run");
    // Native Rust daemon: `<path>/agy-bridge run`
    if exe_name == "agy-bridge" && has_run_arg {
        return true;
    }
    // Legacy Node daemon (for smooth cutover): `node .../agy-bridge/src/cli.mjs run`
    let has_legacy_cli = tokens
        .iter()
        .any(|t| t.ends_with("agy-bridge/src/cli.mjs") || t.ends_with("/agy-bridge"));
    has_legacy_cli && has_run_arg
}

fn read_pid(cfg: &Config) -> Option<i32> {
    let raw = fs::read_to_string(&cfg.pid_file).ok()?;
    let pid: i32 = raw.trim().parse().ok()?;
    if is_bridge_process(pid) {
        Some(pid)
    } else {
        None
    }
}

fn remove_pid_file_if_matches(pid_file: &Path, expected_pid: i32) {
    if let Ok(raw) = fs::read_to_string(pid_file) {
        if raw.trim().parse::<i32>().ok() == Some(expected_pid) {
            let _ = fs::remove_file(pid_file);
        }
    }
}

fn probe_connect_host(host: &str) -> String {
    match host.trim() {
        "0.0.0.0" => "127.0.0.1".to_string(),
        "::" | "[::]" => "[::1]".to_string(),
        h if h.contains(':') && !h.starts_with('[') => format!("[{h}]"),
        h => h.to_string(),
    }
}

fn decode_chunked_body(raw: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    let mut rest = raw;
    loop {
        let crlf = rest.windows(2).position(|w| w == b"\r\n")?;
        let size_line = std::str::from_utf8(&rest[..crlf]).ok()?;
        let size_hex = size_line.split(';').next()?.trim();
        let size = usize::from_str_radix(size_hex, 16).ok()?;
        rest = &rest[crlf + 2..];
        if size == 0 {
            return Some(out);
        }
        if rest.len() < size + 2 || &rest[size..size + 2] != b"\r\n" {
            return None;
        }
        out.extend_from_slice(&rest[..size]);
        rest = &rest[size + 2..];
    }
}

fn probe_health_once(host: &str, port: u16, timeout: Duration) -> Option<(String, serde_json::Value)> {
    let connect_host = probe_connect_host(host);
    let addr = format!("{connect_host}:{port}");
    let mut stream = TcpStream::connect(&addr).ok()?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
    let req = format!(
        "GET /health HTTP/1.1\r\nHost: {connect_host}:{port}\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(req.as_bytes()).ok()?;
    let mut buf = Vec::new();
    let _ = stream.read_to_end(&mut buf);
    let sep = buf.windows(4).position(|w| w == b"\r\n\r\n")?;
    let head = std::str::from_utf8(&buf[..sep]).ok()?;
    let body = &buf[sep + 4..];
    let status_line = head.lines().next()?;
    if !status_line.contains(" 200 ") {
        return None;
    }
    let is_chunked = head.lines().skip(1).any(|line| {
        if let Some((k, v)) = line.split_once(':') {
            k.trim().eq_ignore_ascii_case("transfer-encoding")
                && v.to_ascii_lowercase().contains("chunked")
        } else {
            false
        }
    });
    let decoded_bytes = if is_chunked {
        decode_chunked_body(body)?
    } else {
        body.to_vec()
    };
    let decoded = String::from_utf8(decoded_bytes).ok()?;
    let trimmed = decoded.trim();
    let parsed: serde_json::Value = serde_json::from_str(trimmed).ok()?;
    Some((trimmed.to_string(), parsed))
}

fn wait_for_health(
    host: &str,
    port: u16,
    timeout: Duration,
    mut child: Option<&mut std::process::Child>,
    expected_pid: Option<u32>,
) -> Option<String> {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if let Some(ref mut c) = child {
            if let Ok(Some(_)) = c.try_wait() {
                return None;
            }
        }
        if let Some((body, parsed)) = probe_health_once(host, port, Duration::from_millis(500)) {
            if let Some(want_pid) = expected_pid {
                if parsed.get("pid").and_then(serde_json::Value::as_u64) != Some(want_pid as u64) {
                    std::thread::sleep(Duration::from_millis(120));
                    continue;
                }
            }
            return Some(body);
        }
        std::thread::sleep(Duration::from_millis(120));
    }
    None
}

async fn cmd_run(cfg: Config) -> i32 {
    if let Err(err) = ensure_private_dir(&cfg.state_dir) {
        eprintln!("[agy-bridge] failed to create state dir: {err}");
        return 1;
    }

    // Register SIGTERM / SIGINT BEFORE binding or spawning `agy acp` so early signals shut down cleanly.
    #[cfg(unix)]
    let (mut sigterm, mut sigint) = {
        use tokio::signal::unix::{SignalKind, signal};
        (
            signal(SignalKind::terminate()).expect("SIGTERM handler"),
            signal(SignalKind::interrupt()).expect("SIGINT handler"),
        )
    };

    let pid_file = cfg.pid_file.clone();
    let bridge = match BridgeServer::start(cfg).await {
        Ok(b) => b,
        Err(err) => {
            eprintln!("[agy-bridge] startup failed: {err}");
            return 1;
        }
    };

    let my_pid = std::process::id();
    // Write PID file ONLY after binding succeeds so a second invocation never clobbers a live daemon.
    if let Err(err) = write_private_file(&pid_file, format!("{my_pid}\n").as_bytes()) {
        eprintln!("[agy-bridge] failed to write PID file: {err}");
    }
    println!(
        "[agy-bridge] listening on http://{}:{}",
        format_host_for_url(&bridge.host),
        bridge.port
    );
    let _ = io::stdout().flush();

    let acp_warmup = std::sync::Arc::clone(&bridge.acp);
    tokio::spawn(async move {
        if let Err(err) = acp_warmup.ensure_ready().await {
            eprintln!("[agy-bridge] initial agy acp warmup failed: {err}");
        }
    });

    #[cfg(unix)]
    {
        tokio::select! {
            _ = sigterm.recv() => {}
            _ = sigint.recv() => {}
        }
    }

    // Close listener, flush sessions.json, and terminate agy acp BEFORE unlinking PID file.
    bridge.close().await;
    remove_pid_file_if_matches(&pid_file, my_pid as i32);
    0
}

fn cmd_start(cfg: &Config) -> i32 {
    if cfg.port == 0 {
        eprintln!("Invalid AGY_BRIDGE_PORT: 0 (port 0 is only supported with `agy-bridge run`)");
        return 2;
    }
    if let Some(pid) = read_pid(cfg) {
        println!(
            "agy-bridge is already running (pid {pid}) on http://{}:{}",
            format_host_for_url(&cfg.host),
            cfg.port
        );
        return 0;
    }
    if probe_health_once(&cfg.host, cfg.port, Duration::from_millis(400)).is_some() {
        eprintln!(
            "Another process is already serving /health on http://{}:{} (no matching PID file); stop it first.",
            format_host_for_url(&cfg.host),
            cfg.port
        );
        return 1;
    }
    if let Err(err) = ensure_private_dir(&cfg.state_dir) {
        eprintln!("failed to create state dir: {err}");
        return 1;
    }

    let log_out = match OpenOptions::new()
        .create(true)
        .append(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(&cfg.log_file)
    {
        Ok(f) => {
            let _ = f.set_permissions(fs::Permissions::from_mode(0o600));
            f
        }
        Err(err) => {
            eprintln!("failed to open {}: {err}", cfg.log_file.display());
            return 1;
        }
    };
    let log_err = match log_out.try_clone() {
        Ok(f) => f,
        Err(err) => {
            eprintln!("failed to clone log fd: {err}");
            return 1;
        }
    };

    let exe = match env::current_exe() {
        Ok(p) => p,
        Err(err) => {
            eprintln!("failed to locate current executable: {err}");
            return 1;
        }
    };

    let mut cmd = Command::new(exe);
    cmd.arg("run")
        .stdin(Stdio::null())
        .stdout(Stdio::from(log_out))
        .stderr(Stdio::from(log_err));
    unsafe {
        cmd.pre_exec(|| {
            libc::setsid();
            Ok(())
        });
    }

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(err) => {
            eprintln!("failed to spawn agy-bridge daemon: {err}");
            return 1;
        }
    };
    let child_pid = child.id();

    if wait_for_health(
        &cfg.host,
        cfg.port,
        Duration::from_secs(8),
        Some(&mut child),
        Some(child_pid),
    )
    .is_some()
    {
        println!(
            "agy-bridge started (pid {child_pid}) on http://{}:{}",
            format_host_for_url(&cfg.host),
            cfg.port
        );
        0
    } else {
        if child.try_wait().ok().flatten().is_none() {
            unsafe {
                libc::kill(child_pid as libc::pid_t, libc::SIGTERM);
            }
        }
        eprintln!(
            "agy-bridge failed to become healthy; check {}",
            cfg.log_file.display()
        );
        1
    }
}

fn cmd_stop(cfg: &Config) -> i32 {
    let Some(pid) = read_pid(cfg) else {
        println!("agy-bridge is not running");
        let _ = fs::remove_file(&cfg.pid_file);
        return 0;
    };

    unsafe {
        libc::kill(pid, libc::SIGTERM);
    }
    // Poll actual process liveness (not PID file presence!) so port 8080 & sessions.json finish releasing.
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline && is_bridge_process(pid) {
        std::thread::sleep(Duration::from_millis(100));
    }
    if is_bridge_process(pid) {
        unsafe {
            libc::kill(pid, libc::SIGKILL);
        }
        let kill_deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < kill_deadline && is_bridge_process(pid) {
            std::thread::sleep(Duration::from_millis(50));
        }
    }
    remove_pid_file_if_matches(&cfg.pid_file, pid);
    println!("agy-bridge stopped (pid {pid})");
    0
}

fn cmd_status(cfg: &Config) -> i32 {
    if cfg.port == 0 {
        eprintln!("Invalid AGY_BRIDGE_PORT: 0 (port 0 is only supported with `agy-bridge run`)");
        return 2;
    }
    let Some(pid) = read_pid(cfg) else {
        println!("agy-bridge: stopped");
        return 1;
    };
    match wait_for_health(&cfg.host, cfg.port, Duration::from_millis(1500), None, None) {
        Some(health) => {
            println!(
                "agy-bridge: running (pid {pid}) on http://{}:{} {health}",
                format_host_for_url(&cfg.host),
                cfg.port
            );
            0
        }
        None => {
            println!("agy-bridge: process {pid} alive, but /health unreachable");
            1
        }
    }
}

fn cmd_logs(cfg: &Config) -> i32 {
    if !cfg.log_file.exists() {
        println!("No log file yet at {}", cfg.log_file.display());
        return 0;
    }
    match fs::File::open(&cfg.log_file) {
        Ok(mut f) => {
            let mut stdout = io::stdout();
            if let Err(err) = io::copy(&mut f, &mut stdout) {
                eprintln!("failed to read log file: {err}");
                return 1;
            }
            0
        }
        Err(err) => {
            eprintln!("failed to open {}: {err}", cfg.log_file.display());
            1
        }
    }
}

fn main() {
    let cfg = match Config::from_env() {
        Ok(c) => c,
        Err(err) => {
            eprintln!("{err}");
            std::process::exit(2);
        }
    };

    let sub = env::args().nth(1).unwrap_or_else(|| "run".to_string());
    let code = match sub.as_str() {
        "run" => {
            let rt = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .expect("tokio runtime");
            rt.block_on(cmd_run(cfg))
        }
        "start" => cmd_start(&cfg),
        "stop" => cmd_stop(&cfg),
        "restart" => {
            cmd_stop(&cfg);
            cmd_start(&cfg)
        }
        "status" => cmd_status(&cfg),
        "logs" => cmd_logs(&cfg),
        _ => {
            eprintln!("Usage: agy-bridge [start|stop|restart|status|logs|run]");
            2
        }
    };
    std::process::exit(code);
}
