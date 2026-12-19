pub fn cc_env_bool_is_true(val: &str) -> bool {
    !val.is_empty() && val != "0" && val != "false" && val != "no"
}

pub fn tokenize_cc_flags(val: &str, shell_escaped: bool) -> Result<Vec<String>, String> {
    if !shell_escaped {
        return Ok(val
            .split_ascii_whitespace()
            .map(ToString::to_string)
            .collect());
    }
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_word = false;
    let mut chars = val.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\'' => {
                in_word = true;
                let mut closed = false;
                for c in chars.by_ref() {
                    if c == '\'' {
                        closed = true;
                        break;
                    }
                    cur.push(c);
                }
                if !closed {
                    return Err("unclosed single quote in CC_SHELL_ESCAPED_FLAGS".to_string());
                }
            }
            '"' => {
                in_word = true;
                let mut closed = false;
                while let Some(c) = chars.next() {
                    if c == '"' {
                        closed = true;
                        break;
                    }
                    if c == '\\' {
                        match chars.next() {
                            Some('\n') => {}
                            Some(esc @ ('$' | '`' | '"' | '\\')) => cur.push(esc),
                            Some(other) => {
                                cur.push('\\');
                                cur.push(other);
                            }
                            None => {
                                return Err(
                                    "trailing backslash in double-quoted CC_SHELL_ESCAPED_FLAGS"
                                        .to_string(),
                                );
                            }
                        }
                    } else {
                        cur.push(c);
                    }
                }
                if !closed {
                    return Err("unclosed double quote in CC_SHELL_ESCAPED_FLAGS".to_string());
                }
            }
            '\\' => match chars.next() {
                Some('\n') => {}
                Some(esc) => {
                    in_word = true;
                    cur.push(esc);
                }
                None => {
                    return Err("trailing backslash in CC_SHELL_ESCAPED_FLAGS".to_string());
                }
            },
            '#' if !in_word => {
                for c in chars.by_ref() {
                    if c == '\n' {
                        break;
                    }
                }
            }
            c if c.is_ascii_whitespace() => {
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
    ) {
        return true;
    }
    if let Some(tune_cpu) = tok.strip_prefix("-mtune=") {
        return !tune_cpu.is_empty()
            && tune_cpu
                .bytes()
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

pub fn is_unsafe_single_token(raw_tok: &str) -> bool {
    let Ok(unwrapped) = unwrap_clang_cl_prefix(raw_tok) else {
        return true;
    };
    let tok = unwrapped.to_ascii_lowercase();
    if tok.starts_with('@') {
        return true;
    }
    if tok == "-xclang"
        || tok.starts_with("-xclang=")
        || tok == "-mllvm"
        || tok.starts_with("-mllvm=")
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
    for pref in ["-d", "--define-macro="] {
        if let Some(mname) = tok.strip_prefix(pref) {
            if mname.starts_with("__avx")
                || mname.starts_with("__sse3")
                || mname.starts_with("__ssse3")
                || mname.starts_with("__sse4")
                || mname.starts_with("__fma")
                || mname.starts_with("__gfni")
                || mname.starts_with("__bmi")
                || mname.starts_with("__arm_feature_")
            {
                return true;
            }
        }
    }
    if tok == "--machine"
        || tok.starts_with("--machine=")
        || tok.starts_with("--machine-")
        || tok.starts_with("/arch:")
        || tok.starts_with("-arch:")
    {
        return true;
    }
    if tok.starts_with("-m") {
        return !is_allowed_baseline_m_flag(unwrapped);
    }
    false
}

pub fn find_unsafe_token_in_args(args: &[String]) -> Option<String> {
    let mut idx = 0usize;
    while idx < args.len() {
        let raw_tok = &args[idx];
        let Ok(unwrapped) = unwrap_clang_cl_prefix(raw_tok) else {
            return Some(raw_tok.clone());
        };
        let low = unwrapped.to_ascii_lowercase();
        if matches!(low.as_str(), "-march" | "-mcpu" | "-mtune") {
            let Some(next_raw) = args.get(idx + 1) else {
                return Some(raw_tok.clone());
            };
            let next_clean = strip_outer_quotes(next_raw);
            let joined = format!("{low}={next_clean}");
            if !is_allowed_baseline_m_flag(&joined) {
                return Some(format!("{raw_tok} {next_raw}"));
            }
            idx += 2;
            continue;
        }
        if low == "-arch" {
            let Some(next_raw) = args.get(idx + 1) else {
                return Some(raw_tok.clone());
            };
            let next_low = strip_outer_quotes(next_raw).to_ascii_lowercase();
            if !matches!(next_low.as_str(), "x86_64" | "arm64") {
                return Some(format!("{raw_tok} {next_raw}"));
            }
            idx += 2;
            continue;
        }
        if is_unsafe_single_token(raw_tok) {
            return Some(raw_tok.clone());
        }
        idx += 1;
    }
    None
}

fn find_unsafe_rustflags_token(tokens: &[String]) -> Option<String> {
    let mut idx = 0usize;
    while idx < tokens.len() {
        let raw = strip_outer_quotes(&tokens[idx]);
        let opt = if raw == "-C" || raw == "--codegen" {
            let Some(next) = tokens.get(idx + 1) else {
                return Some(raw.to_string());
            };
            idx += 2;
            strip_outer_quotes(next).to_string()
        } else if let Some(rest) = raw.strip_prefix("-C") {
            idx += 1;
            strip_outer_quotes(rest).to_string()
        } else if let Some(rest) = raw.strip_prefix("--codegen=") {
            idx += 1;
            strip_outer_quotes(rest).to_string()
        } else {
            idx += 1;
            continue;
        };
        let low = opt.to_ascii_lowercase();
        if low == "linker-plugin-lto"
            || (low.starts_with("linker-plugin-lto=")
                && !matches!(
                    low.as_str(),
                    "linker-plugin-lto=no"
                        | "linker-plugin-lto=false"
                        | "linker-plugin-lto=off"
                        | "linker-plugin-lto=0"
                ))
        {
            return Some(format!("-C{opt}"));
        }
        if low == "embed-bitcode"
            || matches!(
                low.as_str(),
                "embed-bitcode=yes"
                    | "embed-bitcode=y"
                    | "embed-bitcode=true"
                    | "embed-bitcode=on"
                    | "embed-bitcode=1"
            )
        {
            return Some(format!("-C{opt}"));
        }
        if let Some(feats) = low.strip_prefix("target-feature=") {
            if feats
                .split(',')
                .any(|f| f.trim().starts_with('+') && f.trim() != "+crt-static")
            {
                return Some(format!("-C{opt}"));
            }
        }
        if let Some(cpu) = low.strip_prefix("target-cpu=") {
            if !matches!(cpu.trim(), "generic" | "x86-64") {
                return Some(format!("-C{opt}"));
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
    if let Some(h) = host {
        if h == target {
            let host_us_dash = h.replace('-', "_");
            let host_us_all = h.replace(['-', '.'], "_");
            for base in ["CFLAGS", "CXXFLAGS", "CPPFLAGS"] {
                push_unique(&mut vars, format!("HOST_{base}"));
                push_unique(&mut vars, format!("{base}_{host_us_dash}"));
                push_unique(&mut vars, format!("{base}_{host_us_all}"));
                push_unique(&mut vars, format!("{base}_{h}"));
            }
        }
    }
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
    if let Some(h) = host {
        if h == target {
            let host_us_dash = h.replace('-', "_");
            let host_us_all = h.replace(['-', '.'], "_");
            for base in ["CC", "CXX"] {
                push_unique(&mut vars, format!("HOST_{base}"));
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

pub fn find_first_unsafe_env_flag<F>(
    target: &str,
    host: Option<&str>,
    mut get_var: F,
) -> Option<(String, String)>
where
    F: FnMut(&str) -> Option<String>,
{
    let shell_escaped = get_var("CC_SHELL_ESCAPED_FLAGS")
        .as_deref()
        .is_some_and(cc_env_bool_is_true);

    for var in candidate_env_flag_vars(target, host) {
        let Some(val) = get_var(&var) else {
            continue;
        };
        let toks = match tokenize_cc_flags(&val, shell_escaped) {
            Ok(t) => t,
            Err(reason) => return Some((var, reason)),
        };
        if let Some(bad) = find_unsafe_token_in_args(&toks) {
            return Some((var, bad));
        }
    }

    for var in candidate_compiler_vars(target, host) {
        let Some(val) = get_var(&var) else {
            continue;
        };
        let toks = match tokenize_cc_flags(&val, shell_escaped) {
            Ok(t) => t,
            Err(reason) => return Some((var, reason)),
        };
        if toks.len() > 1 {
            let first_base = toks[0]
                .rsplit(['/', '\\'])
                .next()
                .unwrap_or("")
                .to_ascii_lowercase();
            let start = if matches!(
                first_base.as_str(),
                "ccache" | "sccache" | "ccache.exe" | "sccache.exe"
            ) && toks.len() > 2
                && !toks[1].starts_with('-')
                && !toks[1].starts_with('@')
            {
                2
            } else {
                1
            };
            if let Some(bad) = find_unsafe_token_in_args(&toks[start..]) {
                return Some((var, bad));
            }
        }
    }

    if let Some(enc_rf) = get_var("CARGO_ENCODED_RUSTFLAGS") {
        let toks: Vec<String> = enc_rf
            .split('\x1f')
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .collect();
        if let Some(bad) = find_unsafe_rustflags_token(&toks) {
            return Some(("CARGO_ENCODED_RUSTFLAGS".to_string(), bad));
        }
    } else if let Some(rf) = get_var("RUSTFLAGS") {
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
