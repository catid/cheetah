pub fn is_unsafe_isa_or_lto_token(raw_tok: &str) -> bool {
    let mut tok = raw_tok.trim().to_ascii_lowercase();
    if let Some(rest) = tok.strip_prefix("/clang:") {
        tok = rest.to_string();
    }
    let allowed_march = matches!(
        tok.as_str(),
        "-march=x86-64"
            | "-march=armv8-a"
            | "-march=armv8-a+simd"
            | "-march=armv8-a+simd+nosve+nocrypto+nosha3"
            | "-march=armv8-a+nosve+nocrypto+nosha3"
    );
    let allowed_mcpu = matches!(
        tok.as_str(),
        "-mcpu=generic" | "-mcpu=generic+nosve+nocrypto+nosha3"
    );
    if tok.starts_with("-march=") && !allowed_march {
        return true;
    }
    if tok.starts_with("-mcpu=") && !allowed_mcpu {
        return true;
    }
    tok.starts_with("-mavx")
        || tok == "-mgfni"
        || tok == "-msse3"
        || tok == "-mssse3"
        || tok.starts_with("-msse4")
        || tok == "-mbmi"
        || tok == "-mbmi2"
        || tok == "-mlzcnt"
        || tok == "-mpopcnt"
        || tok == "-mpclmul"
        || tok == "-mvpclmulqdq"
        || tok == "-maes"
        || tok == "-mvaes"
        || tok.starts_with("-msha")
        || tok.starts_with("-msve")
        || tok == "-mcrypto"
        || tok == "-mfma"
        || tok == "-mf16c"
        || tok == "-flto"
        || tok.starts_with("-flto=")
        || tok == "-msse2avx"
        || tok.contains("-msse2avx")
        || tok.starts_with("/arch:avx")
        || tok.starts_with("-arch:avx")
        || tok.starts_with("/arch:armv8.")
        || tok.starts_with("-arch:armv8.")
        || tok.starts_with("/arch:armv9")
        || tok.starts_with("-arch:armv9")
        || tok == "/gl"
        || tok == "-gl"
}

pub fn candidate_env_flag_vars(target: &str, host: Option<&str>) -> Vec<String> {
    let target_us = target.replace('-', "_");
    let mut vars = vec![
        "CFLAGS".to_string(),
        "CXXFLAGS".to_string(),
        "CPPFLAGS".to_string(),
        "TARGET_CFLAGS".to_string(),
        "TARGET_CXXFLAGS".to_string(),
        "TARGET_CPPFLAGS".to_string(),
        format!("CFLAGS_{target_us}"),
        format!("CXXFLAGS_{target_us}"),
        format!("CPPFLAGS_{target_us}"),
        format!("CFLAGS_{target}"),
        format!("CXXFLAGS_{target}"),
        format!("CPPFLAGS_{target}"),
    ];
    if let Some(h) = host {
        if h == target {
            let host_us = h.replace('-', "_");
            for v in [
                "HOST_CFLAGS".to_string(),
                "HOST_CXXFLAGS".to_string(),
                "HOST_CPPFLAGS".to_string(),
                format!("CFLAGS_{host_us}"),
                format!("CXXFLAGS_{host_us}"),
                format!("CPPFLAGS_{host_us}"),
                format!("CFLAGS_{h}"),
                format!("CXXFLAGS_{h}"),
                format!("CPPFLAGS_{h}"),
            ] {
                if !vars.contains(&v) {
                    vars.push(v);
                }
            }
        }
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
    for var in candidate_env_flag_vars(target, host) {
        let Some(val) = get_var(&var) else {
            continue;
        };
        let toks: Vec<&str> = val.split_whitespace().collect();
        for (idx, &raw_tok) in toks.iter().enumerate() {
            let combined = if (raw_tok.eq_ignore_ascii_case("-march")
                || raw_tok.eq_ignore_ascii_case("-mcpu"))
                && idx + 1 < toks.len()
            {
                Some(format!("{raw_tok}={}", toks[idx + 1]))
            } else {
                None
            };
            let bad = is_unsafe_isa_or_lto_token(raw_tok)
                || combined
                    .as_deref()
                    .is_some_and(is_unsafe_isa_or_lto_token);
            if bad {
                return Some((var, combined.unwrap_or_else(|| raw_tok.to_string())));
            }
        }
    }
    None
}
