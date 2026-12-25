// Zero-dependency C++17 streaming session scanner for multi-GB JSONL and Markdown logs.
// Compile: g++ -O3 -std=c++17 fast_session_scanner.cpp -o fast_session_scanner

#include <algorithm>
#include <cctype>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace {

bool is_url_char(unsigned char ch) {
    return std::isalnum(ch) || ch == '-' || ch == '.' || ch == '_' || ch == '~' || ch == '/' || ch == ':' || ch == '%';
}

std::string to_lower_ascii(const std::string& input) {
    std::string out = input;
    for (char& ch : out) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
}

std::string escape_json(const std::string& input) {
    std::string out;
    out.reserve(input.size());
    for (char ch : input) {
        if (ch == '"') out += "\\\"";
        else if (ch == '\\') out += "\\\\";
        else if (static_cast<unsigned char>(ch) >= 32) out += ch;
    }
    return out;
}

struct Metrics {
    std::size_t files_scanned = 0;
    std::uint64_t lines_scanned = 0;
    std::uint64_t bytes_scanned = 0;
    std::uint64_t question_lines = 0;
    std::uint64_t directive_lines = 0;
    std::uint64_t secret_marker_hits = 0;
    std::map<std::string, std::uint64_t> domains;
    std::map<std::string, std::uint64_t> github_repos;
};

void scan_line(const std::string& line, Metrics& m) {
    m.lines_scanned += 1;
    m.bytes_scanned += line.size();
    const std::string lower = to_lower_ascii(line);

    if (line.find('?') != std::string::npos) m.question_lines += 1;
    if (lower.find("always ") != std::string::npos ||
        lower.find("never ") != std::string::npos ||
        lower.find("must ") != std::string::npos ||
        lower.find("do not ") != std::string::npos) {
        m.directive_lines += 1;
    }
    if (line.find("ghp_") != std::string::npos ||
        line.find("sk-proj-") != std::string::npos ||
        line.find("AKIA") != std::string::npos ||
        line.find("BEGIN PRIVATE KEY") != std::string::npos) {
        m.secret_marker_hits += 1;
    }

    std::size_t pos = 0;
    while (pos < line.size()) {
        std::size_t hit = line.find("https://", pos);
        if (hit == std::string::npos) break;
        std::size_t end = hit + 8;
        while (end < line.size() && is_url_char(static_cast<unsigned char>(line[end]))) {
            end += 1;
        }
        while (end > hit + 8 && (line[end - 1] == '.' || line[end - 1] == ',' || line[end - 1] == ';' || line[end - 1] == ':')) {
            end -= 1;
        }
        std::string after = line.substr(hit + 8, end - (hit + 8));
        std::size_t slash = after.find('/');
        std::string host = to_lower_ascii(slash == std::string::npos ? after : after.substr(0, slash));
        if (!host.empty() && host.find("localhost") == std::string::npos && host.rfind("127.", 0) != 0) {
            m.domains[host] += 1;
            if ((host == "github.com" || host == "www.github.com") && slash != std::string::npos) {
                std::string rest = after.substr(slash + 1);
                std::size_t s1 = rest.find('/');
                if (s1 != std::string::npos && s1 > 0) {
                    std::string owner = rest.substr(0, s1);
                    std::string tail = rest.substr(s1 + 1);
                    std::size_t s2 = tail.find('/');
                    std::string repo = (s2 == std::string::npos ? tail : tail.substr(0, s2));
                    if (repo.size() > 4 && repo.substr(repo.size() - 4) == ".git") {
                        repo = repo.substr(0, repo.size() - 4);
                    }
                    if (!repo.empty() && owner != "features" && owner != "topics") {
                        m.github_repos[owner + "/" + repo] += 1;
                    }
                }
            }
        }
        pos = end;
    }
}

void print_top(const std::map<std::string, std::uint64_t>& counts, const std::string& key_name, std::size_t limit) {
    std::vector<std::pair<std::string, std::uint64_t>> vec(counts.begin(), counts.end());
    std::sort(vec.begin(), vec.end(), [](const auto& a, const auto& b) {
        if (a.second != b.second) return a.second > b.second;
        return a.first < b.first;
    });
    if (vec.size() > limit) vec.resize(limit);
    std::cout << "[";
    for (std::size_t i = 0; i < vec.size(); ++i) {
        if (i > 0) std::cout << ",";
        std::cout << "{\"" << key_name << "\":\"" << escape_json(vec[i].first) << "\",\"count\":" << vec[i].second << "}";
    }
    std::cout << "]";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: fast_session_scanner <file1> [file2 ...]\n";
        return 2;
    }
    const auto t0 = std::chrono::steady_clock::now();
    Metrics metrics;
    for (int i = 1; i < argc; ++i) {
        std::ifstream fin(argv[i], std::ios::in | std::ios::binary);
        if (!fin.is_open()) continue;
        metrics.files_scanned += 1;
        std::string line;
        while (std::getline(fin, line)) {
            scan_line(line, metrics);
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double mb_per_sec = elapsed_ms > 0.0
        ? (static_cast<double>(metrics.bytes_scanned) / (1024.0 * 1024.0)) / (elapsed_ms / 1000.0)
        : 0.0;

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "{\"runtime\":\"cpp17_stdlib\",\"files_scanned\":" << metrics.files_scanned
              << ",\"lines_scanned\":" << metrics.lines_scanned
              << ",\"bytes_scanned\":" << metrics.bytes_scanned
              << ",\"elapsed_ms\":" << elapsed_ms
              << ",\"throughput_mb_per_sec\":" << mb_per_sec
              << ",\"question_lines\":" << metrics.question_lines
              << ",\"directive_lines\":" << metrics.directive_lines
              << ",\"secret_marker_hits\":" << metrics.secret_marker_hits
              << ",\"top_domains\":";
    print_top(metrics.domains, "domain", 15);
    std::cout << ",\"top_github_repos\":";
    print_top(metrics.github_repos, "repo", 15);
    std::cout << "}\n";
    return 0;
}
