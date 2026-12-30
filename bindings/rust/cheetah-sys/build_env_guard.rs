use std::ffi::{OsStr, OsString};

/// Mandatory preprocessor definitions shared across every Cheetah C++ compilation group.
/// Enforces `_HAS_EXCEPTIONS=0` on MSVC / `clang-cl` so STL headers never emit C++ throws.
pub fn common_cxx_group_defines(is_msvc_like: bool) -> &'static [(&'static str, &'static str)] {
    if is_msvc_like {
        &[("_HAS_EXCEPTIONS", "0")]
    } else {
        &[]
    }
}

/// Mandatory baseline C++ compiler flags shared across every Cheetah C++ compilation group.
/// Enforces C++20 with zero exceptions, zero RTTI, and zero LTO across MSVC, `clang-cl`, GCC, and Clang.
pub fn common_cxx_group_flags(is_msvc_cl: bool, is_clang_cl: bool) -> &'static [&'static str] {
    if is_msvc_cl {
        &["/std:c++20", "/GL-", "/GR-", "/EHs-c-", "/W4", "/wd4324"]
    } else if is_clang_cl {
        &[
            "/std:c++20",
            "/GL-",
            "/GR-",
            "/EHs-c-",
            "/W4",
            "/wd4324",
            "-Wno-unused-command-line-argument",
        ]
    } else {
        &[
            "-std=c++20",
            "-fno-exceptions",
            "-fno-rtti",
            "-fno-lto",
            "-fvisibility=hidden",
            "-Wall",
            "-Wextra",
        ]
    }
}

pub fn cc_env_bool_is_true_os(val: &OsStr) -> bool {
    !val.is_empty() && val != "0" && val != "false" && val != "no"
}

pub fn cc_env_bool_is_true(val: &str) -> bool {
    cc_env_bool_is_true_os(OsStr::new(val))
}

fn validate_env_text(val: &OsStr, allow_unit_sep: bool) -> Result<&str, String> {
    let Some(text) = val.to_str() else {
        return Err("non-UTF-8 environment value".to_string());
    };
    for ch in text.chars() {
        if ch.is_control() {
            let allowed = ch == ' ' || ch == '\t' || (allow_unit_sep && ch == '\x1f');
            if !allowed {
                return Err(format!("control character U+{:04X}", ch as u32));
            }
        } else if ch.is_whitespace() && !ch.is_ascii() {
            return Err(format!("non-ASCII whitespace U+{:04X}", ch as u32));
        }
    }
    Ok(text)
}

fn shlex_parse_double(
    chars: &mut std::iter::Peekable<std::str::Chars<'_>>,
    out: &mut String,
) -> Result<(), String> {
    while let Some(ch) = chars.next() {
        match ch {
            '\\' => match chars.next() {
                Some(esc @ ('$' | '`' | '"' | '\\')) => out.push(esc),
                Some('\n') => {}
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => {
                    return Err(
                        "trailing backslash in double-quoted CC_SHELL_ESCAPED_FLAGS".to_string()
                    );
                }
            },
            '"' => return Ok(()),
            other => out.push(other),
        }
    }
    Err("unclosed double quote in CC_SHELL_ESCAPED_FLAGS".to_string())
}

fn shlex_parse_single(
    chars: &mut std::iter::Peekable<std::str::Chars<'_>>,
    out: &mut String,
) -> Result<(), String> {
    for ch in chars.by_ref() {
        if ch == '\'' {
            return Ok(());
        }
        out.push(ch);
    }
    Err("unclosed single quote in CC_SHELL_ESCAPED_FLAGS".to_string())
}

fn shlex_parse_word(
    mut ch: char,
    chars: &mut std::iter::Peekable<std::str::Chars<'_>>,
) -> Result<String, String> {
    let mut word = String::new();
    loop {
        match ch {
            '"' => shlex_parse_double(chars, &mut word)?,
            '\'' => shlex_parse_single(chars, &mut word)?,
            '\\' => match chars.next() {
                Some('\n') => {}
                Some(esc) => word.push(esc),
                None => {
                    return Err("trailing backslash in CC_SHELL_ESCAPED_FLAGS".to_string());
                }
            },
            ' ' | '\t' | '\n' => break,
            other => word.push(other),
        }
        let Some(next_ch) = chars.next() else {
            break;
        };
        ch = next_ch;
    }
    Ok(word)
}

/// Tokenizes `*FLAGS` matching `cc 1.15.0` (`shlex 2.0.1` when `shell_escaped` is true,
/// `str::split_ascii_whitespace` when `shell_escaped` is false) and fails closed on
/// malformed quoting or trailing escapes.
pub fn tokenize_cc_flags(val: &str, shell_escaped: bool) -> Result<Vec<String>, String> {
    if !shell_escaped {
        return Ok(val
            .split_ascii_whitespace()
            .map(ToString::to_string)
            .collect());
    }
    let mut out = Vec::new();
    let mut chars = val.chars().peekable();
    while let Some(mut ch) = chars.next() {
        let mut have_word_start = true;
        loop {
            match ch {
                ' ' | '\t' | '\n' => {}
                '#' => {
                    for c in chars.by_ref() {
                        if c == '\n' {
                            break;
                        }
                    }
                }
                _ => break,
            }
            if let Some(next_ch) = chars.next() {
                ch = next_ch;
            } else {
                have_word_start = false;
                break;
            }
        }
        if !have_word_start {
            break;
        }
        out.push(shlex_parse_word(ch, &mut chars)?);
    }
    Ok(out)
}

/// Tokenizes MSVC `cl.exe` / `clang-cl` `CL` and `_CL_` environment strings:
/// `cl.exe` and `clang-cl` translate `#` -> `=` before parsing Windows double-quoted arguments.
/// We reject `#` outright and also fail closed on unclosed quotes when parsing Windows arguments.
pub fn tokenize_msvc_cl_env(val: &str) -> Result<Vec<String>, String> {
    if val.contains('#') {
        return Err("disallowed '#' option assignment in CL/_CL_".to_string());
    }
    let normalized = val.replace('#', "=");
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_word = false;
    let mut in_quotes = false;
    let mut chars = normalized.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\\' => {
                in_word = true;
                let mut bs_count = 1usize;
                while chars.peek() == Some(&'\\') {
                    chars.next();
                    bs_count += 1;
                }
                if chars.peek() == Some(&'"') {
                    chars.next();
                    for _ in 0..(bs_count / 2) {
                        cur.push('\\');
                    }
                    if bs_count % 2 == 1 {
                        cur.push('"');
                    } else {
                        in_quotes = !in_quotes;
                    }
                } else {
                    for _ in 0..bs_count {
                        cur.push('\\');
                    }
                }
            }
            '"' => {
                in_word = true;
                in_quotes = !in_quotes;
            }
            c if !in_quotes && c.is_ascii_whitespace() => {
                if in_word {
                    out.push(std::mem::take(&mut cur));
                    in_word = false;
                }
            }
            c => {
                in_word = true;
                cur.push(c);
            }
        }
    }
    if in_quotes {
        return Err("unclosed double quote in CL/_CL_".to_string());
    }
    if in_word {
        out.push(cur);
    }
    Ok(out)
}

pub fn is_allowed_baseline_m_flag(raw_case_tok: &str) -> bool {
    if matches!(
        raw_case_tok,
        "-M" | "-MM" | "-MD" | "-MMD" | "-MP" | "-MG" | "-MV"
    ) {
        return true;
    }
    let tok = raw_case_tok.to_ascii_lowercase();
    if matches!(
        tok.as_str(),
        "-march=x86-64"
            | "-march=armv8-a"
            | "-march=armv8-a+simd"
            | "-march=armv8-a+simd+nosve+nocrypto+nosha3"
            | "-march=armv8-a+nosve+nocrypto+nosha3"
            | "-mcpu=generic"
            | "-mcpu=generic+nosve+nocrypto+nosha3"
            | "-m64"
            | "-m32"
            | "-mx32"
            | "-mno-omit-frame-pointer"
            | "-momit-frame-pointer"
            | "-momit-leaf-frame-pointer"
            | "-mno-omit-leaf-frame-pointer"
            | "-mno-red-zone"
            | "-mred-zone"
            | "-mstackrealign"
            | "-mcmodel=small"
            | "-mcmodel=medium"
            | "-mcmodel=large"
            | "-mcmodel=tiny"
            | "-mcmodel=kernel"
            | "-mtls-dialect=gnu"
            | "-mtls-dialect=gnu2"
            | "-mtls-dialect=trad"
            | "-mtls-dialect=desc"
            | "-mabi=sysv"
            | "-mabi=lp64"
            | "-mlittle-endian"
            | "-mhard-float"
            | "-mbranch-protection=none"
            | "-mbranch-protection=standard"
            | "-mbranch-protection=pac-ret"
            | "-mbranch-protection=bti"
            | "-mbranch-protection=pac-ret+leaf"
            | "-mbranch-protection=pac-ret+bti"
            | "-mno-avx"
            | "-mno-avx2"
            | "-mno-avx512f"
            | "-mno-sse3"
            | "-mno-ssse3"
            | "-mno-sse4"
            | "-mno-sse4.1"
            | "-mno-sse4.2"
            | "-mno-sse2avx"
            | "-mno-fma"
            | "-mno-fma4"
            | "-mno-gfni"
            | "-mno-bmi"
            | "-mno-bmi2"
            | "-mno-lzcnt"
            | "-mno-popcnt"
            | "-mno-aes"
            | "-mno-pclmul"
            | "-mno-sha"
            | "-mno-outline-atomics"
            | "-mno-lse"
            | "-mno-crc"
            | "-mno-simd128"
            | "-mno-relaxed-simd"
    ) {
        return true;
    }
    if let Some(tune_cpu) = tok.strip_prefix("-mtune=") {
        let bytes = tune_cpu.as_bytes();
        return bytes.first().is_some_and(u8::is_ascii_alphanumeric)
            && bytes
                .iter()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'));
    }
    tok.starts_with("-mmacosx-version-min=")
        || tok.starts_with("-mmacos-version-min=")
        || tok.starts_with("-miphoneos-version-min=")
        || tok.starts_with("-mios-version-min=")
}

fn strip_outer_quotes(s: &str) -> &str {
    let t = s.trim();
    if t.len() >= 2
        && ((t.starts_with('"') && t.ends_with('"'))
            || (t.starts_with('\'') && t.ends_with('\'')))
    {
        &t[1..t.len() - 1]
    } else {
        t
    }
}

fn unwrap_clang_cl_prefix(raw: &str) -> Result<&str, ()> {
    let mut cur = strip_outer_quotes(raw);
    loop {
        let low = cur.to_ascii_lowercase();
        if low.starts_with("/clang:") || low.starts_with("-clang:") {
            cur = strip_outer_quotes(&cur[7..]);
            if cur.is_empty() {
                return Err(());
            }
        } else {
            return Ok(cur);
        }
    }
}

fn extract_leading_macro_ident(s: &str) -> (&str, &str) {
    let end = s
        .char_indices()
        .find(|&(idx, c)| {
            if idx == 0 {
                !(c.is_ascii_alphabetic() || c == '_')
            } else {
                !(c.is_ascii_alphanumeric() || c == '_')
            }
        })
        .map(|(idx, _)| idx)
        .unwrap_or(s.len());
    (&s[..end], &s[end..])
}

fn is_unsafe_macro_define_body(raw_body: &str) -> bool {
    let deq = raw_body.replace('"', "");
    let body = strip_outer_quotes(&deq).trim().to_ascii_lowercase();
    if body.is_empty() {
        return true;
    }
    let (ident, rest) = extract_leading_macro_ident(&body);
    if ident.is_empty() {
        return true;
    }
    if ident == "_has_exceptions" {
        // Fail closed on any comment/whitespace/junk suffix (e.g. `_HAS_EXCEPTIONS/**/=1`
        // or `_HAS_EXCEPTIONS/**/=0`); accept strictly exact `=0` or `#0`.
        return !matches!(rest, "=0" | "#0");
    }
    ident.starts_with("__avx")
        || ident.starts_with("__sse3")
        || ident.starts_with("__ssse3")
        || ident.starts_with("__sse4")
        || ident.starts_with("__fma")
        || ident.starts_with("__gfni")
        || ident.starts_with("__bmi")
        || ident.starts_with("__sve")
        || ident.starts_with("__arm_neon")
        || ident.starts_with("__arm_feature_")
}

fn is_unsafe_macro_undef_body(raw_body: &str) -> bool {
    let deq = raw_body.replace('"', "");
    let body = strip_outer_quotes(&deq).trim().to_ascii_lowercase();
    if body.is_empty() {
        return true;
    }
    let (ident, _rest) = extract_leading_macro_ident(&body);
    if ident.is_empty() {
        return true;
    }
    ident == "_has_exceptions"
}

fn is_unsafe_single_token_core(raw_tok: &str) -> bool {
    let Ok(unwrapped) = unwrap_clang_cl_prefix(raw_tok) else {
        return true;
    };
    let tok = unwrapped.to_ascii_lowercase();
    if tok.starts_with('@') {
        return true;
    }
    if tok == "-xclang"
        || tok.starts_with("-xclang=")
        || tok == "/xclang"
        || tok.starts_with("/xclang=")
        || tok == "-mllvm"
        || tok.starts_with("-mllvm=")
        || tok == "/mllvm"
        || tok.starts_with("/mllvm=")
        || tok == "-xassembler"
        || tok.starts_with("-xassembler=")
        || tok == "-xpreprocessor"
        || tok.starts_with("-xpreprocessor=")
        || tok == "-xlinker"
        || tok.starts_with("-xlinker=")
        || tok == "-for-assembler"
        || tok.starts_with("-for-assembler=")
        || tok == "--for-assembler"
        || tok.starts_with("--for-assembler=")
        || tok == "-for-linker"
        || tok.starts_with("-for-linker=")
        || tok == "--for-linker"
        || tok.starts_with("--for-linker=")
        || tok.starts_with("-wa,")
        || tok.starts_with("-wp,")
        || tok.starts_with("-wl,")
        || tok.starts_with("-wc,")
        || tok.starts_with("-xarch_")
        || tok == "-specs"
        || tok == "--specs"
        || tok.starts_with("-specs=")
        || tok.starts_with("--specs=")
        || tok == "--config"
        || tok.starts_with("--config=")
        || tok == "-plugin"
        || tok.starts_with("-plugin=")
        || tok.starts_with("-fplugin=")
        || tok == "-target-feature"
        || tok == "--target-feature"
        || tok.starts_with("-target-feature=")
        || tok.starts_with("--target-feature=")
        || tok == "-target-cpu"
        || tok == "--target-cpu"
        || tok.starts_with("-target-cpu=")
        || tok.starts_with("--target-cpu=")
        || tok == "-tune-cpu"
        || tok == "--tune-cpu"
        || tok.starts_with("-tune-cpu=")
        || tok.starts_with("--tune-cpu=")
    {
        return true;
    }
    if tok == "-flto"
        || tok.starts_with("-flto=")
        || tok == "-ffat-lto-objects"
        || tok == "-fno-fat-lto-objects"
        || tok == "-fembed-bitcode"
        || tok.starts_with("-fembed-bitcode=")
        || tok == "-fwhole-program"
        || tok == "-emit-llvm"
        || tok == "--emit-llvm"
        || tok == "/gl"
        || tok == "-gl"
        || tok == "/ltcg"
        || tok == "-ltcg"
        || tok.starts_with("/ltcg:")
        || tok.starts_with("-ltcg:")
    {
        return true;
    }
    if tok == "-fexceptions"
        || tok == "-fcxx-exceptions"
        || tok == "-frtti"
        || tok == "/gr"
        || tok == "-gr"
    {
        return true;
    }
    if (tok.starts_with("/eh") || tok.starts_with("-eh"))
        && !matches!(
            tok.as_str(),
            "/ehs-c-" | "-ehs-c-" | "/ehc-s-" | "-ehc-s-" | "/ehs-" | "-ehs-" | "/ehc-" | "-ehc-"
        )
    {
        return true;
    }
    for pref in ["-d", "/d", "--define-macro="] {
        if let Some(mbody) = tok.strip_prefix(pref) {
            if is_unsafe_macro_define_body(mbody) {
                return true;
            }
        }
    }
    for pref in ["-u", "/u", "--undefine-macro="] {
        if let Some(mbody) = tok.strip_prefix(pref) {
            if is_unsafe_macro_undef_body(mbody) {
                return true;
            }
        }
    }
    if tok == "--machine"
        || tok.starts_with("--machine=")
        || tok.starts_with("--machine-")
        || tok.starts_with("/arch:")
        || tok.starts_with("-arch:")
        || tok.starts_with("/favor:")
        || tok.starts_with("-favor:")
    {
        return true;
    }
    if tok.starts_with("-m") {
        return !is_allowed_baseline_m_flag(unwrapped);
    }
    false
}

pub fn is_unsafe_single_token(raw_tok: &str) -> bool {
    if is_unsafe_single_token_core(raw_tok) {
        return true;
    }
    if raw_tok.contains('"') {
        let dequoted = raw_tok.replace('"', "");
        if is_unsafe_single_token_core(&dequoted) {
            return true;
        }
    }
    false
}

/// Validates every argument 1-by-1 without ever skipping `idx + 1`, preventing two-token
/// option desynchronization (e.g. `-I <flag-name> <disallowed-flag>`).
pub fn find_unsafe_token_in_args(args: &[String]) -> Option<String> {
    for (idx, raw_tok) in args.iter().enumerate() {
        let Ok(unwrapped) = unwrap_clang_cl_prefix(raw_tok) else {
            return Some(raw_tok.clone());
        };
        let low = unwrapped.to_ascii_lowercase();
        if low == "-arch" {
            let Some(next_raw) = args.get(idx + 1) else {
                return Some(raw_tok.clone());
            };
            let next_low = strip_outer_quotes(next_raw).to_ascii_lowercase();
            if !matches!(next_low.as_str(), "x86_64" | "arm64") {
                return Some(format!("{raw_tok} {next_raw}"));
            }
            continue;
        }
        if matches!(low.as_str(), "-d" | "/d" | "--define-macro") {
            let Some(next_raw) = args.get(idx + 1) else {
                return Some(raw_tok.clone());
            };
            let next_unw = unwrap_clang_cl_prefix(next_raw).unwrap_or(next_raw);
            if is_unsafe_macro_define_body(next_unw) {
                return Some(format!("{raw_tok} {next_raw}"));
            }
            continue;
        }
        if matches!(low.as_str(), "-u" | "/u" | "--undefine-macro") {
            let Some(next_raw) = args.get(idx + 1) else {
                return Some(raw_tok.clone());
            };
            let next_unw = unwrap_clang_cl_prefix(next_raw).unwrap_or(next_raw);
            if is_unsafe_macro_undef_body(next_unw) {
                return Some(format!("{raw_tok} {next_raw}"));
            }
            continue;
        }
        if is_unsafe_single_token(raw_tok) {
            return Some(raw_tok.clone());
        }
    }
    None
}

fn is_unsafe_rustflags_codegen_val(raw_opt: &str) -> bool {
    let trimmed = strip_outer_quotes(raw_opt).trim();
    let (raw_key, raw_val) = match trimmed.split_once('=') {
        Some((k, v)) => (k, Some(v)),
        None => (trimmed, None),
    };
    let key = strip_outer_quotes(raw_key)
        .trim()
        .to_ascii_lowercase()
        .replace('_', "-");
    let val = raw_val.map(|v| strip_outer_quotes(v).trim().to_ascii_lowercase());

    match key.as_str() {
        "lto" | "linker-plugin-lto" | "embed-bitcode" => {
            !matches!(val.as_deref(), Some("no" | "n" | "false" | "off" | "0"))
        }
        "target-feature" => {
            let Some(feats) = val.as_deref() else {
                return true;
            };
            feats.split(',').any(|f| {
                let t = f.trim();
                t.starts_with('+') && t != "+crt-static"
            })
        }
        "target-cpu" => !matches!(val.as_deref(), Some("generic" | "x86-64")),
        _ => false,
    }
}

fn is_unsafe_rustflags_z_val(raw_opt: &str) -> bool {
    let trimmed = strip_outer_quotes(raw_opt).trim();
    let (raw_key, raw_val) = match trimmed.split_once('=') {
        Some((k, v)) => (k, Some(v)),
        None => (trimmed, None),
    };
    let key = strip_outer_quotes(raw_key)
        .trim()
        .to_ascii_lowercase()
        .replace('_', "-");
    let val = raw_val.map(|v| strip_outer_quotes(v).trim().to_ascii_lowercase());

    if matches!(
        key.as_str(),
        "cross-lang-lto" | "thinlto" | "lto" | "embed-bitcode"
    ) {
        return !matches!(val.as_deref(), Some("no" | "n" | "false" | "off" | "0"));
    }
    false
}

/// Validates every rustc token 1-by-1 (`idx += 1` strictly) and normalizes `_` -> `-` on
/// `-C` / `--codegen` / `-Z` keys so `-Ctarget_feature`, `-Ctarget_cpu`, `-Clinker_plugin_lto`,
/// and `-Clto` are handled identically to their hyphenated spellings.
fn find_unsafe_rustflags_token(tokens: &[String]) -> Option<String> {
    for (idx, tok) in tokens.iter().enumerate() {
        let raw = strip_outer_quotes(tok);
        if raw == "-C" || raw == "--codegen" {
            let Some(next) = tokens.get(idx + 1) else {
                return Some(raw.to_string());
            };
            if is_unsafe_rustflags_codegen_val(next) {
                return Some(format!("-C{}", strip_outer_quotes(next)));
            }
        } else if let Some(rest) = raw.strip_prefix("-C") {
            if is_unsafe_rustflags_codegen_val(rest) {
                return Some(format!("-C{}", strip_outer_quotes(rest)));
            }
        } else if let Some(rest) = raw.strip_prefix("--codegen=") {
            if is_unsafe_rustflags_codegen_val(rest) {
                return Some(format!("-C{}", strip_outer_quotes(rest)));
            }
        } else if raw == "-Z" {
            let Some(next) = tokens.get(idx + 1) else {
                return Some(raw.to_string());
            };
            if is_unsafe_rustflags_z_val(next) {
                return Some(format!("-Z{}", strip_outer_quotes(next)));
            }
        } else if let Some(rest) = raw.strip_prefix("-Z") {
            if is_unsafe_rustflags_z_val(rest) {
                return Some(format!("-Z{}", strip_outer_quotes(rest)));
            }
        }
    }
    None
}

fn push_unique(vars: &mut Vec<String>, item: String) {
    if !vars.contains(&item) {
        vars.push(item);
    }
}

pub fn candidate_env_flag_vars(target: &str, host: Option<&str>) -> Vec<String> {
    let target_us_dash = target.replace('-', "_");
    let target_us_all = target.replace(['-', '.'], "_");
    let mut vars = Vec::new();
    for base in ["CFLAGS", "CXXFLAGS", "CPPFLAGS"] {
        push_unique(&mut vars, base.to_string());
        push_unique(&mut vars, format!("TARGET_{base}"));
        push_unique(&mut vars, format!("{base}_{target_us_dash}"));
        push_unique(&mut vars, format!("{base}_{target_us_all}"));
        push_unique(&mut vars, format!("{base}_{target}"));
    }
    if host.is_none() || host == Some(target) {
        for base in ["CFLAGS", "CXXFLAGS", "CPPFLAGS"] {
            push_unique(&mut vars, format!("HOST_{base}"));
        }
        if let Some(h) = host {
            let host_us_dash = h.replace('-', "_");
            let host_us_all = h.replace(['-', '.'], "_");
            for base in ["CFLAGS", "CXXFLAGS", "CPPFLAGS"] {
                push_unique(&mut vars, format!("{base}_{host_us_dash}"));
                push_unique(&mut vars, format!("{base}_{host_us_all}"));
                push_unique(&mut vars, format!("{base}_{h}"));
            }
        }
    }
    push_unique(&mut vars, "CL".to_string());
    push_unique(&mut vars, "_CL_".to_string());
    vars
}

pub fn candidate_compiler_vars(target: &str, host: Option<&str>) -> Vec<String> {
    let target_us_dash = target.replace('-', "_");
    let target_us_all = target.replace(['-', '.'], "_");
    let mut vars = Vec::new();
    for base in ["CC", "CXX"] {
        push_unique(&mut vars, base.to_string());
        push_unique(&mut vars, format!("TARGET_{base}"));
        push_unique(&mut vars, format!("{base}_{target_us_dash}"));
        push_unique(&mut vars, format!("{base}_{target_us_all}"));
        push_unique(&mut vars, format!("{base}_{target}"));
    }
    if host.is_none() || host == Some(target) {
        for base in ["CC", "CXX"] {
            push_unique(&mut vars, format!("HOST_{base}"));
        }
        if let Some(h) = host {
            let host_us_dash = h.replace('-', "_");
            let host_us_all = h.replace(['-', '.'], "_");
            for base in ["CC", "CXX"] {
                push_unique(&mut vars, format!("{base}_{host_us_dash}"));
                push_unique(&mut vars, format!("{base}_{host_us_all}"));
                push_unique(&mut vars, format!("{base}_{h}"));
            }
        }
    }
    vars
}

pub fn watched_env_vars(target: &str, host: Option<&str>) -> Vec<String> {
    let mut vars = vec![
        "CC_SHELL_ESCAPED_FLAGS".to_string(),
        "CC_KNOWN_WRAPPER_CUSTOM".to_string(),
        "CCC_OVERRIDE_OPTIONS".to_string(),
        "CARGO_ENCODED_RUSTFLAGS".to_string(),
        "RUSTFLAGS".to_string(),
    ];
    for v in candidate_env_flag_vars(target, host) {
        push_unique(&mut vars, v);
    }
    for v in candidate_compiler_vars(target, host) {
        push_unique(&mut vars, v);
    }
    vars
}

pub fn find_first_unsafe_env_flag_os<F>(
    target: &str,
    host: Option<&str>,
    mut get_var_os: F,
) -> Option<(String, String)>
where
    F: FnMut(&str) -> Option<OsString>,
{
    let shell_escaped = if let Some(raw_se) = get_var_os("CC_SHELL_ESCAPED_FLAGS") {
        let se_text = match validate_env_text(&raw_se, false) {
            Ok(t) => t,
            Err(reason) => return Some(("CC_SHELL_ESCAPED_FLAGS".to_string(), reason)),
        };
        cc_env_bool_is_true(se_text)
    } else {
        false
    };

    if let Some(raw_wrapper) = get_var_os("CC_KNOWN_WRAPPER_CUSTOM") {
        if let Err(reason) = validate_env_text(&raw_wrapper, false) {
            return Some(("CC_KNOWN_WRAPPER_CUSTOM".to_string(), reason));
        }
    }

    if let Some(raw_ccc) = get_var_os("CCC_OVERRIDE_OPTIONS") {
        let ccc_text = match validate_env_text(&raw_ccc, false) {
            Ok(t) => t,
            Err(reason) => return Some(("CCC_OVERRIDE_OPTIONS".to_string(), reason)),
        };
        if !ccc_text.trim().is_empty() {
            return Some((
                "CCC_OVERRIDE_OPTIONS".to_string(),
                ccc_text.trim().to_string(),
            ));
        }
    }

    for var in candidate_env_flag_vars(target, host) {
        let Some(raw_val) = get_var_os(&var) else {
            continue;
        };
        let val = match validate_env_text(&raw_val, false) {
            Ok(t) => t,
            Err(reason) => return Some((var, reason)),
        };
        if matches!(var.as_str(), "CL" | "_CL_") {
            let win_toks = match tokenize_msvc_cl_env(val) {
                Ok(t) => t,
                Err(reason) => return Some((var, reason)),
            };
            if let Some(bad) = find_unsafe_token_in_args(&win_toks) {
                return Some((var, bad));
            }
            let ws_toks = val
                .split_ascii_whitespace()
                .map(ToString::to_string)
                .collect::<Vec<_>>();
            if let Some(bad) = find_unsafe_token_in_args(&ws_toks) {
                return Some((var, bad));
            }
            continue;
        }
        let toks = match tokenize_cc_flags(val, shell_escaped) {
            Ok(t) => t,
            Err(reason) => return Some((var, reason)),
        };
        if let Some(bad) = find_unsafe_token_in_args(&toks) {
            return Some((var, bad));
        }
    }

    // `cc 1.15.0` `env_tool` always splits `CC`/`CXX` via `str::split_whitespace()`,
    // ignoring `CC_SHELL_ESCAPED_FLAGS`. Match that exact tokenization and inspect every
    // trailing token starting at index 1.
    for var in candidate_compiler_vars(target, host) {
        let Some(raw_val) = get_var_os(&var) else {
            continue;
        };
        let val = match validate_env_text(&raw_val, false) {
            Ok(t) => t,
            Err(reason) => return Some((var, reason)),
        };
        let toks: Vec<String> = val.split_whitespace().map(ToString::to_string).collect();
        if let Some(first) = toks.first() {
            if first.starts_with('-') || first.starts_with('@') {
                return Some((var, first.clone()));
            }
        }
        if toks.len() > 1 {
            if let Some(bad) = find_unsafe_token_in_args(&toks[1..]) {
                return Some((var, bad));
            }
        }
    }

    if let Some(raw_enc_rf) = get_var_os("CARGO_ENCODED_RUSTFLAGS") {
        let enc_rf = match validate_env_text(&raw_enc_rf, true) {
            Ok(t) => t,
            Err(reason) => return Some(("CARGO_ENCODED_RUSTFLAGS".to_string(), reason)),
        };
        let toks: Vec<String> = enc_rf
            .split('\x1f')
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .collect();
        if let Some(bad) = find_unsafe_rustflags_token(&toks) {
            return Some(("CARGO_ENCODED_RUSTFLAGS".to_string(), bad));
        }
    }
    if let Some(raw_rf) = get_var_os("RUSTFLAGS") {
        let rf = match validate_env_text(&raw_rf, false) {
            Ok(t) => t,
            Err(reason) => return Some(("RUSTFLAGS".to_string(), reason)),
        };
        let toks: Vec<String> = rf
            .split_ascii_whitespace()
            .map(ToString::to_string)
            .collect();
        if let Some(bad) = find_unsafe_rustflags_token(&toks) {
            return Some(("RUSTFLAGS".to_string(), bad));
        }
    }

    None
}

pub fn find_first_unsafe_env_flag<F>(
    target: &str,
    host: Option<&str>,
    mut get_var: F,
) -> Option<(String, String)>
where
    F: FnMut(&str) -> Option<String>,
{
    find_first_unsafe_env_flag_os(target, host, |k| get_var(k).map(OsString::from))
}


#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SystemCheetahResolution {
    ExplicitDir(std::path::PathBuf),
    PkgConfig {
        search_dirs: Vec<std::path::PathBuf>,
        libs: Vec<String>,
    },
    SystemDefault,
}

pub fn try_locate_source_root(manifest_dir: &std::path::Path) -> Option<std::path::PathBuf> {
    let staged = manifest_dir.join("_csrc");
    if staged.join("include/cheetah.h").is_file() {
        return Some(staged);
    }
    if manifest_dir.parent().and_then(|p| p.file_name()) == Some(std::ffi::OsStr::new("package")) {
        return None;
    }
    let repo_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .and_then(|p| p.parent())?;
    if repo_root.join("include/cheetah.h").is_file() {
        Some(repo_root.to_path_buf())
    } else {
        None
    }
}

pub fn has_cheetah_library_artifact(dir: &std::path::Path) -> bool {
    dir.join("libcheetah.so").exists()
        || dir.join("libcheetah.dylib").exists()
        || dir.join("cheetah.dll").exists()
        || dir.join("libcheetah.a").exists()
        || dir.join("cheetah.lib").exists()
}

pub fn parse_pkg_config_libs(stdout: &str) -> (Vec<std::path::PathBuf>, Vec<String>) {
    let mut dirs = Vec::new();
    let mut libs = Vec::new();
    if let Ok(tokens) = tokenize_cc_flags(stdout, false) {
        let mut idx = 0usize;
        while idx < tokens.len() {
            let tok = &tokens[idx];
            if let Some(rest) = tok.strip_prefix("-L") {
                if !rest.is_empty() {
                    dirs.push(std::path::PathBuf::from(rest));
                } else if idx + 1 < tokens.len() {
                    idx += 1;
                    if !tokens[idx].is_empty() {
                        dirs.push(std::path::PathBuf::from(&tokens[idx]));
                    }
                }
            } else if let Some(rest) = tok.strip_prefix("-l") {
                if !rest.is_empty() {
                    libs.push(rest.to_string());
                } else if idx + 1 < tokens.len() {
                    idx += 1;
                    if !tokens[idx].is_empty() {
                        libs.push(tokens[idx].clone());
                    }
                }
            }
            idx += 1;
        }
    }
    if libs.is_empty() {
        libs.push("cheetah".to_string());
    }
    (dirs, libs)
}

pub fn resolve_system_cheetah_plan(
    manifest_dir: &std::path::Path,
    cheetah_lib_dir: Option<&OsStr>,
    pkg_config_stdout: Option<&str>,
) -> SystemCheetahResolution {
    if let Some(raw_dir) = cheetah_lib_dir {
        if !raw_dir.is_empty() {
            return SystemCheetahResolution::ExplicitDir(std::path::PathBuf::from(raw_dir));
        }
    }
    if let Some(src_root) = try_locate_source_root(manifest_dir) {
        let candidate = src_root.join("build");
        if candidate.is_dir() && has_cheetah_library_artifact(&candidate) {
            return SystemCheetahResolution::ExplicitDir(candidate);
        }
    }
    if let Some(stdout) = pkg_config_stdout {
        let (search_dirs, libs) = parse_pkg_config_libs(stdout);
        return SystemCheetahResolution::PkgConfig { search_dirs, libs };
    }
    SystemCheetahResolution::SystemDefault
}
