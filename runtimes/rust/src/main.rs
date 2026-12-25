use std::collections::BTreeMap;
use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::time::Instant;

#[derive(Default)]
struct ScanMetrics {
    files_scanned: usize,
    lines_scanned: u64,
    bytes_scanned: u64,
    question_lines: u64,
    directive_lines: u64,
    secret_marker_hits: u64,
    domains: BTreeMap<String, u64>,
    github_repos: BTreeMap<String, u64>,
    packages: BTreeMap<String, u64>,
}

fn is_url_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~' | b'/' | b':' | b'%')
}

fn scan_line(line: &str, metrics: &mut ScanMetrics) {
    metrics.lines_scanned += 1;
    metrics.bytes_scanned += line.len() as u64;
    let lower = line.to_ascii_lowercase();

    if line.contains('?') {
        metrics.question_lines += 1;
    }
    if lower.contains("always ")
        || lower.contains("never ")
        || lower.contains("must ")
        || lower.contains("do not ")
        || lower.contains("our goal is")
    {
        metrics.directive_lines += 1;
    }
    if line.contains("ghp_")
        || line.contains("sk-proj-")
        || line.contains("AKIA")
        || line.contains("BEGIN PRIVATE KEY")
        || line.contains("ak_tensor_")
    {
        metrics.secret_marker_hits += 1;
    }

    let bytes = line.as_bytes();
    let mut idx = 0usize;
    while idx + 8 < bytes.len() {
        if &bytes[idx..idx + 8] == b"https://" || (idx + 7 < bytes.len() && &bytes[idx..idx + 7] == b"http://") {
            let start = idx;
            let scheme_len = if &bytes[idx..idx + 8] == b"https://" { 8 } else { 7 };
            let mut end = start + scheme_len;
            while end < bytes.len() && is_url_char(bytes[end]) {
                end += 1;
            }
            let url = line[start..end].trim_end_matches(|c: char| matches!(c, '.' | ',' | ';' | ':' | ')'));
            let after = &url[scheme_len..];
            let host = after.split('/').next().unwrap_or("").to_ascii_lowercase();
            if !host.is_empty() && !host.contains("localhost") && !host.starts_with("127.") {
                *metrics.domains.entry(host.clone()).or_insert(0) += 1;
                if host == "github.com" || host == "www.github.com" {
                    let segs: Vec<&str> = after.split('/').skip(1).filter(|s| !s.is_empty()).collect();
                    if segs.len() >= 2 {
                        let owner = segs[0];
                        let repo = segs[1].trim_end_matches(".git");
                        if !owner.is_empty() && !repo.is_empty() && owner != "features" && owner != "topics" {
                            let key = format!("{}/{}", owner, repo);
                            *metrics.github_repos.entry(key).or_insert(0) += 1;
                        }
                    }
                }
            }
            idx = end;
        } else {
            idx += 1;
        }
    }

    for marker in ["pip install ", "uv add ", "npm install ", "cargo add "] {
        if let Some(pos) = lower.find(marker) {
            let tail = &lower[pos + marker.len()..];
            if let Some(raw_pkg) = tail.split_whitespace().next() {
                let pkg = raw_pkg
                    .trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '-' && c != '_' && c != '@')
                    .to_string();
                if pkg.len() >= 2 && !pkg.starts_with('-') {
                    *metrics.packages.entry(pkg).or_insert(0) += 1;
                }
            }
        }
    }
}

fn scan_file(path: &Path, metrics: &mut ScanMetrics) {
    if let Ok(file) = File::open(path) {
        metrics.files_scanned += 1;
        let mut reader = BufReader::with_capacity(1 << 16, file);
        let mut buf = String::new();
        while let Ok(n) = reader.read_line(&mut buf) {
            if n == 0 {
                break;
            }
            scan_line(&buf, metrics);
            buf.clear();
        }
    }
}

fn escape_json(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    out
}

fn top_entries(map: &BTreeMap<String, u64>, limit: usize) -> Vec<(String, u64)> {
    let mut pairs: Vec<(String, u64)> = map.iter().map(|(k, v)| (k.clone(), *v)).collect();
    pairs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    pairs.truncate(limit);
    pairs
}

fn render_pairs(pairs: &[(String, u64)], key_name: &str) -> String {
    let items: Vec<String> = pairs
        .iter()
        .map(|(k, v)| format!("{{\"{}\":\"{}\",\"count\":{}}}", key_name, escape_json(k), v))
        .collect();
    format!("[{}]", items.join(","))
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("Usage: session-org-brain-fast-scanner <file1> [file2 ...]");
        std::process::exit(2);
    }
    let start = Instant::now();
    let mut metrics = ScanMetrics::default();
    for raw in &args {
        let p = Path::new(raw);
        if p.is_file() {
            scan_file(p, &mut metrics);
        }
    }
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    let mb_per_sec = if elapsed_ms > 0.0 {
        (metrics.bytes_scanned as f64 / (1024.0 * 1024.0)) / (elapsed_ms / 1000.0)
    } else {
        0.0
    };
    let top_domains = top_entries(&metrics.domains, 15);
    let top_repos = top_entries(&metrics.github_repos, 15);
    let top_pkgs = top_entries(&metrics.packages, 15);

    println!(
        "{{\"runtime\":\"rust_stdlib\",\"files_scanned\":{},\"lines_scanned\":{},\"bytes_scanned\":{},\"elapsed_ms\":{:.2},\"throughput_mb_per_sec\":{:.2},\"question_lines\":{},\"directive_lines\":{},\"secret_marker_hits\":{},\"top_domains\":{},\"top_github_repos\":{},\"top_packages\":{}}}",
        metrics.files_scanned,
        metrics.lines_scanned,
        metrics.bytes_scanned,
        elapsed_ms,
        mb_per_sec,
        metrics.question_lines,
        metrics.directive_lines,
        metrics.secret_marker_hits,
        render_pairs(&top_domains, "domain"),
        render_pairs(&top_repos, "repo"),
        render_pairs(&top_pkgs, "package"),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_repos_packages_directives_and_questions() {
        let mut m = ScanMetrics::default();
        scan_line(
            "Always run pip install pytest after cloning https://github.com/example-org/sample-rust-brain. Does it pass?",
            &mut m,
        );
        assert_eq!(m.lines_scanned, 1);
        assert_eq!(m.question_lines, 1);
        assert_eq!(m.directive_lines, 1);
        assert_eq!(m.domains.get("github.com"), Some(&1));
        assert_eq!(m.github_repos.get("example-org/sample-rust-brain"), Some(&1));
        assert_eq!(m.packages.get("pytest"), Some(&1));
    }
}
