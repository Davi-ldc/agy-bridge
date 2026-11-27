//! Configuration, paths, loopback checks, private file helpers, and macOS process metrics.

use std::env;
use std::ffi::CStr;
use std::fs::{self, DirBuilder, OpenOptions};
use std::io::Write;
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use http::HeaderValue;

pub const DEFAULT_HOST: &str = "127.0.0.1";
pub const DEFAULT_PORT: u16 = 8080;
pub const DEFAULT_MODEL: &str = "gemini-4-neon-xhigh";
pub const DEFAULT_SEED_MODEL: &str = "gemini-3.8-flash-low";

#[derive(Debug, Clone)]
pub struct Config {
    pub host: String,
    pub port: u16,
    pub auth_token: String,
    pub agy_bin: String,
    pub default_model: String,
    pub seed_model: String,
    pub idle_ttl_ms: u64,
    pub waiting_tool_ttl_ms: u64,
    pub max_idle_sessions: usize,
    pub tool_batch_ms: u64,
    pub max_seed_chunks: usize,
    pub max_persisted_sessions: usize,
    pub persist_ttl_ms: u64,
    pub store_flush_ms: u64,
    pub acp_recycle_sessions: u64,
    pub acp_recycle_mb: u64,
    pub session_store_path: Option<PathBuf>,
    pub prewarm: bool,
    pub state_dir: PathBuf,
    pub sandbox_cwd: PathBuf,
    pub overflow_dir: PathBuf,
    pub pid_file: PathBuf,
    pub log_file: PathBuf,
}

impl Config {
    pub fn from_env() -> Result<Self, String> {
        let home = resolve_home_dir();
        let state_dir = match env_non_empty("AGY_STATE_DIR") {
            Some(dir) => PathBuf::from(dir),
            None => {
                let h = home.as_ref().ok_or_else(|| {
                    "Unable to determine HOME directory (set HOME or AGY_STATE_DIR)".to_string()
                })?;
                h.join(".local").join("state").join("agy-bridge")
            }
        };
        let sandbox_cwd = state_dir.join("workspace");
        let overflow_dir = state_dir.join("overflow");
        let pid_file = state_dir.join("agy-bridge.pid");
        let log_file = state_dir.join("agy-bridge.log");

        let host = env_non_empty("AGY_BRIDGE_HOST").unwrap_or_else(|| DEFAULT_HOST.to_string());

        let raw_port = env_non_empty("AGY_BRIDGE_PORT")
            .or_else(|| env_non_empty("PORT"))
            .unwrap_or_else(|| DEFAULT_PORT.to_string());
        let port: u16 = raw_port
            .parse()
            .map_err(|_| format!("Invalid AGY_BRIDGE_PORT: {raw_port}"))?;

        let auth_token = env::var("AGY_BRIDGE_TOKEN").unwrap_or_default();
        let agy_bin = resolve_default_agy_bin(home.as_deref());
        let default_model =
            env_non_empty("AGY_DEFAULT_MODEL").unwrap_or_else(|| DEFAULT_MODEL.to_string());
        let seed_model =
            env_non_empty("AGY_SEED_MODEL").unwrap_or_else(|| DEFAULT_SEED_MODEL.to_string());

        let idle_ttl_ms = env_u64("AGY_SESSION_TTL_MS", 24 * 60 * 60 * 1000, true);
        let waiting_tool_ttl_ms = env_u64("AGY_WAITING_TOOL_TTL_MS", 60 * 60 * 1000, true);
        let max_idle_sessions = env_usize("AGY_MAX_IDLE_SESSIONS", 16, true);
        let tool_batch_ms = env_u64("AGY_TOOL_BATCH_MS", 0, false);
        // Keep Flash seeding strictly under agy's ~215k-token auto-checkpoint cliff (~45-50k/chunk + ~20k system).
        let max_seed_chunks = env_usize("AGY_MAX_SEED_CHUNKS", 3, false);
        let max_persisted_sessions = env_usize("AGY_MAX_PERSISTED_SESSIONS", 500, true);
        let persist_ttl_ms = env_u64("AGY_PERSIST_TTL_MS", 30 * 24 * 60 * 60 * 1000, true);
        let store_flush_ms = env_u64("AGY_STORE_FLUSH_MS", 250, false);
        let acp_recycle_sessions = env_u64("AGY_ACP_RECYCLE_SESSIONS", 300, false);
        let acp_recycle_mb = env_u64("AGY_ACP_RECYCLE_MB", 1024, false);

        let session_store_path = match env::var("AGY_SESSION_STORE_PATH") {
            Ok(val) if val.trim().eq_ignore_ascii_case("none") || val.trim().is_empty() => None,
            Ok(val) => Some(PathBuf::from(val)),
            Err(_) => Some(state_dir.join("sessions.json")),
        };

        let prewarm = env::var("AGY_DISABLE_PREWARM").map(|v| v != "1").unwrap_or(true);

        Ok(Self {
            host,
            port,
            auth_token,
            agy_bin,
            default_model,
            seed_model,
            idle_ttl_ms,
            waiting_tool_ttl_ms,
            max_idle_sessions,
            tool_batch_ms,
            max_seed_chunks,
            max_persisted_sessions,
            persist_ttl_ms,
            store_flush_ms,
            acp_recycle_sessions,
            acp_recycle_mb,
            session_store_path,
            prewarm,
            state_dir,
            sandbox_cwd,
            overflow_dir,
            pid_file,
            log_file,
        })
    }
}

/// Resolve the current user's home directory via `$HOME` or `getpwuid(getuid())` — never falling back to `/tmp`.
pub fn resolve_home_dir() -> Option<PathBuf> {
    if let Some(h) = env::var_os("HOME") {
        if !h.is_empty() {
            return Some(PathBuf::from(h));
        }
    }
    #[cfg(unix)]
    unsafe {
        let pw = libc::getpwuid(libc::getuid());
        if !pw.is_null() && !(*pw).pw_dir.is_null() {
            let cstr = CStr::from_ptr((*pw).pw_dir);
            if let Ok(s) = cstr.to_str() {
                if !s.is_empty() {
                    return Some(PathBuf::from(s));
                }
            }
        }
    }
    None
}

fn resolve_default_agy_bin(home: Option<&Path>) -> String {
    if let Some(v) = env_non_empty("AGY_BIN") {
        return v;
    }
    if let Some(h) = home {
        let local_bin = h.join(".local").join("bin").join("agy");
        if local_bin.exists() {
            return local_bin.to_string_lossy().into_owned();
        }
    }
    "agy".to_string()
}

fn env_non_empty(key: &str) -> Option<String> {
    env::var(key).ok().filter(|v| !v.trim().is_empty())
}

fn env_u64(key: &str, default: u64, nonzero_only: bool) -> u64 {
    match env::var(key).ok().and_then(|v| v.trim().parse::<u64>().ok()) {
        Some(v) if !nonzero_only || v > 0 => v,
        _ => default,
    }
}

fn env_usize(key: &str, default: usize, nonzero_only: bool) -> usize {
    match env::var(key).ok().and_then(|v| v.trim().parse::<usize>().ok()) {
        Some(v) if !nonzero_only || v > 0 => v,
        _ => default,
    }
}

/// Create a private (`0700`) directory, verifying it is a real directory (not a symlink) owned by this user.
pub fn ensure_private_dir(path: &Path) -> std::io::Result<()> {
    DirBuilder::new().recursive(true).mode(0o700).create(path)?;
    let meta = fs::symlink_metadata(path)?;
    if !meta.file_type().is_dir() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("{} is not a real directory", path.display()),
        ));
    }
    let uid = unsafe { libc::getuid() };
    if meta.uid() != uid {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            format!("{} is not owned by current user", path.display()),
        ));
    }
    if (meta.mode() & 0o777) != 0o700 {
        fs::set_permissions(path, fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

/// Write data to a private (`0600`) file without following symlinks, tightening mode via FD before writing.
pub fn write_private_file(path: &Path, data: &[u8]) -> std::io::Result<()> {
    let mut file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)?;
    file.set_permissions(fs::Permissions::from_mode(0o600))?;
    file.write_all(data)?;
    file.flush()?;
    Ok(())
}

/// Create a brand-new private (`0600`) file with `O_CREAT | O_EXCL | O_NOFOLLOW` (for atomic temp files).
pub fn write_private_file_excl(path: &Path, data: &[u8]) -> std::io::Result<()> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)?;
    file.set_permissions(fs::Permissions::from_mode(0o600))?;
    file.write_all(data)?;
    file.flush()?;
    Ok(())
}

pub fn is_loopback_address(host: &str) -> bool {
    matches!(
        host.to_ascii_lowercase().as_str(),
        "127.0.0.1" | "localhost" | "::1" | "[::1]"
    )
}

/// Strictly validate a `host[:port]` authority string as loopback-only.
/// Accepts ONLY `127.0.0.1`, `localhost`, or `[::1]` (case-insensitive), optionally followed by `:<u16>`.
pub fn is_loopback_host_str(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.bytes().any(|b| b.is_ascii_whitespace()) {
        return false;
    }
    let (host, port_opt) = if let Some(rest) = trimmed.strip_prefix('[') {
        let Some(end) = rest.find(']') else {
            return false;
        };
        let host = &trimmed[..=end + 1];
        let after = &rest[end + 1..];
        if after.is_empty() {
            (host, None)
        } else if let Some(p) = after.strip_prefix(':') {
            (host, Some(p))
        } else {
            return false;
        }
    } else if let Some((h, p)) = trimmed.split_once(':') {
        (h, Some(p))
    } else {
        (trimmed, None)
    };

    if !is_loopback_address(host) || host == "::1" {
        return false;
    }

    if let Some(p) = port_opt {
        if p.is_empty() || !p.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
        if p.parse::<u16>().is_err() {
            return false;
        }
    }
    true
}

/// Validate the HTTP `Host` header for loopback servers.
/// Fails closed on non-UTF8 values, empty values, malformed authorities, and missing `Host` on HTTP/1.1.
pub fn validate_loopback_host_header(header: Option<&HeaderValue>, is_http11: bool) -> bool {
    match header {
        None => !is_http11,
        Some(val) => match val.to_str() {
            Ok(s) => is_loopback_host_str(s),
            Err(_) => false,
        },
    }
}

/// Validate an optional HTTP `Origin` header to prevent cross-site browser CSRF against loopback servers.
/// Absent `Origin` is allowed (non-browser CLI/SDK clients); present `Origin` must be `http(s)://<loopback>[:port]`.
pub fn is_loopback_origin_header(header: Option<&HeaderValue>) -> bool {
    let Some(val) = header else {
        return true;
    };
    let Ok(s) = val.to_str() else {
        return false;
    };
    let trimmed = s.trim();
    let rest = if let Some(r) = trimmed.strip_prefix("http://") {
        r
    } else if let Some(r) = trimmed.strip_prefix("https://") {
        r
    } else {
        return false;
    };
    if rest.contains('/') || rest.contains('?') || rest.contains('#') {
        return false;
    }
    is_loopback_host_str(rest)
}

pub fn format_host_for_url(host: &str) -> String {
    if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]")
    } else {
        host.to_string()
    }
}

pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Fill `buf` with cryptographically secure random bytes via macOS `arc4random_buf`.
pub fn fill_random(buf: &mut [u8]) {
    #[cfg(target_os = "macos")]
    unsafe {
        libc::arc4random_buf(buf.as_mut_ptr().cast(), buf.len());
    }
    #[cfg(not(target_os = "macos"))]
    {
        use std::io::Read;
        if let Ok(mut f) = fs::File::open("/dev/urandom") {
            let _ = f.read_exact(buf);
        }
    }
}

pub fn random_hex(num_bytes: usize) -> String {
    let mut buf = vec![0u8; num_bytes];
    fill_random(&mut buf);
    hex_encode(&buf)
}

pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

pub fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    let mut i = 0;
    while i < bytes.len() {
        let b0 = bytes[i];
        let b1 = if i + 1 < bytes.len() { bytes[i + 1] } else { 0 };
        let b2 = if i + 2 < bytes.len() { bytes[i + 2] } else { 0 };
        out.push(TABLE[(b0 >> 2) as usize] as char);
        out.push(TABLE[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
        if i + 1 < bytes.len() {
            out.push(TABLE[(((b1 & 0x0f) << 2) | (b2 >> 6)) as usize] as char);
        } else {
            out.push('=');
        }
        if i + 2 < bytes.len() {
            out.push(TABLE[(b2 & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        i += 3;
    }
    out
}

/// Constant-time equality comparison for bearer / API key tokens.
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Physical memory footprint in MiB for `pid` (matches macOS `footprint` / Activity Monitor).
pub fn pid_footprint_mb(pid: libc::pid_t) -> u64 {
    if pid <= 0 {
        return 0;
    }
    #[cfg(target_os = "macos")]
    unsafe {
        let mut info: libc::rusage_info_v4 = std::mem::zeroed();
        let rc = libc::proc_pid_rusage(
            pid,
            libc::RUSAGE_INFO_V4,
            (&mut info as *mut libc::rusage_info_v4).cast(),
        );
        if rc == 0 {
            let bytes = if info.ri_phys_footprint > 0 {
                info.ri_phys_footprint
            } else {
                info.ri_resident_size
            };
            return (bytes + 512 * 1024) / (1024 * 1024);
        }
    }
    0
}

/// Physical memory footprint in MiB for the current process.
pub fn current_footprint_mb() -> u64 {
    pid_footprint_mb(unsafe { libc::getpid() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loopback_host_checks() {
        assert!(validate_loopback_host_header(None, false));
        assert!(!validate_loopback_host_header(None, true));
        assert!(is_loopback_host_str("127.0.0.1:8080"));
        assert!(is_loopback_host_str("127.0.0.1"));
        assert!(is_loopback_host_str("localhost:8080"));
        assert!(is_loopback_host_str("LOCALHOST"));
        assert!(is_loopback_host_str("[::1]:8080"));
        assert!(is_loopback_host_str("[::1]"));
        assert!(!is_loopback_host_str(""));
        assert!(!is_loopback_host_str("   "));
        assert!(!is_loopback_host_str("evil.com:8080"));
        assert!(!is_loopback_host_str("127.0.0.1.evil.com:8080"));
        assert!(!is_loopback_host_str("[::1]evil.com"));
        assert!(!is_loopback_host_str("127.0.0.1:evil.com"));
        assert!(!is_loopback_host_str("localhost:80@evil.com"));
        assert!(!is_loopback_host_str("localhost:99999"));
        let non_ascii = HeaderValue::from_bytes(b"evil.com\x80").unwrap();
        assert!(!validate_loopback_host_header(Some(&non_ascii), true));
    }

    #[test]
    fn loopback_origin_checks() {
        assert!(is_loopback_origin_header(None));
        assert!(is_loopback_origin_header(Some(&HeaderValue::from_static("http://localhost:3000"))));
        assert!(is_loopback_origin_header(Some(&HeaderValue::from_static("https://127.0.0.1:8443"))));
        assert!(is_loopback_origin_header(Some(&HeaderValue::from_static("http://[::1]:8080"))));
        assert!(!is_loopback_origin_header(Some(&HeaderValue::from_static("null"))));
        assert!(!is_loopback_origin_header(Some(&HeaderValue::from_static("https://evil.com"))));
        assert!(!is_loopback_origin_header(Some(&HeaderValue::from_static("http://127.0.0.1:8080/path"))));
    }

    #[test]
    fn base64_and_hex_vectors() {
        assert_eq!(hex_encode(&[0x00, 0xab, 0xff]), "00abff");
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
    }

    #[test]
    fn footprint_is_sane() {
        let mb = current_footprint_mb();
        assert!(mb < 2048);
    }
}
