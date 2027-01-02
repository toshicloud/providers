//! The built-in local presets (Ollama, LM Studio, vLLM, llama.cpp): endpoints that may name a loopback address
//! whichever layer names them, once user or managed `providers` names the provider: the address is a
//! preset's, and its provider is enabled. The catalog plugin builds their provider entries from
//! this table.

/// One local preset: its provider id, display name, wire, base URL and auth type, when the preset sets one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LocalPreset {
    pub id: &'static str,
    pub name: &'static str,
    pub wire: &'static str,
    pub base_url: &'static str,
    /// The `auth.type` the preset gives an entry that names none: `none` for a local preset, which takes no key.
    pub auth: Option<&'static str>,
}

pub const LOCAL_PRESETS: [LocalPreset; 4] = [
    LocalPreset {
        id: "ollama",
        name: "Ollama",
        wire: "ollama",
        base_url: "http://127.0.0.1:11434/v1",
        auth: Some("none"),
    },
    LocalPreset {
        id: "lmstudio",
        name: "LM Studio",
        wire: "openai-chat",
        base_url: "http://127.0.0.1:1234/v1",
        auth: Some("none"),
    },
    LocalPreset {
        id: "vllm",
        name: "vLLM",
        wire: "openai-chat",
        base_url: "http://127.0.0.1:8000/v1",
        auth: Some("none"),
    },
    LocalPreset {
        id: "llama-cpp",
        name: "llama.cpp",
        wire: "openai-chat",
        base_url: "http://127.0.0.1:8080/v1",
        auth: Some("none"),
    },
];

/// One built-in enterprise cloud preset (`bedrock-api`, `vertex-express`, `azure-foundry`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CloudPreset {
    pub id: &'static str,
    pub name: &'static str,
    pub wire: &'static str,
    /// Default public `https://` endpoint when fixed; `None` when the user configures a
    /// region- or resource-specific `providers.<id>.base_url`.
    pub base_url: Option<&'static str>,
    pub auth: &'static str,
    pub env_vars: &'static [&'static str],
}

pub const CLOUD_PRESETS: [CloudPreset; 3] = [
    CloudPreset {
        id: "bedrock-api",
        name: "Amazon Bedrock (API Key)",
        wire: "anthropic-messages",
        base_url: None,
        auth: "api_key",
        env_vars: &["AWS_BEARER_TOKEN_BEDROCK"],
    },
    CloudPreset {
        id: "vertex-express",
        name: "Google Vertex AI (Express)",
        wire: "google",
        base_url: Some("https://aiplatform.googleapis.com/v1/publishers/google"),
        auth: "api_key",
        env_vars: &["VERTEX_API_KEY"],
    },
    CloudPreset {
        id: "azure-foundry",
        name: "Azure AI Foundry",
        wire: "openai-responses",
        base_url: None,
        auth: "api_key",
        env_vars: &["AZURE_OPENAI_API_KEY"],
    },
];

pub fn cloud_preset(id: &str) -> Option<&'static CloudPreset> {
    CLOUD_PRESETS.iter().find(|p| p.id == id)
}

/// Whether `url` is a local preset's base URL, compared as written except for one trailing `/`.
pub fn is_local_preset(url: &str) -> bool {
    let url = url.strip_suffix('/').unwrap_or(url);
    LOCAL_PRESETS.iter().any(|p| p.base_url == url)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::entry::{Endpoint, Source};

    #[test]
    fn a_preset_url_matches_only_as_written() {
        assert!(is_local_preset("http://127.0.0.1:11434/v1"));
        assert!(is_local_preset("http://127.0.0.1:1234/v1"));
        assert!(is_local_preset("http://127.0.0.1:8000/v1"));
        assert!(is_local_preset("http://127.0.0.1:8080/v1"));
        assert!(!is_local_preset("http://127.0.0.1:6666/v1"));
        assert!(!is_local_preset("http://127.0.0.1:11434/v1/extra"));
        assert!(!is_local_preset("http://localhost:11434/v1"));
    }

    #[test]
    fn llama_cpp_takes_no_key_and_is_closed_until_its_provider_is_enabled() {
        let p = LOCAL_PRESETS.iter().find(|p| p.id == "llama-cpp").unwrap();
        assert_eq!(
            (p.base_url, p.wire, p.auth),
            ("http://127.0.0.1:8080/v1", "openai-chat", Some("none"))
        );
        let endpoint = Endpoint {
            url: p.base_url.to_owned(),
            source: Source::Preset,
        };
        assert!(!endpoint.may_name_local(false));
        assert!(endpoint.may_name_local(true));
    }

    /// Review finding 525.3: one trailing `/` doesn't count, as the kernel's egress rule reads it; its twin, two of
    /// them or a path past the preset's, is no preset's.
    #[test]
    fn a_preset_url_with_one_trailing_slash_is_the_presets_and_its_twin_isnt() {
        for p in LOCAL_PRESETS {
            assert!(is_local_preset(&format!("{}/", p.base_url)), "{}", p.id);
            assert!(!is_local_preset(&format!("{}//", p.base_url)), "{}", p.id);
            assert!(!is_local_preset(&format!("{}/x/", p.base_url)), "{}", p.id);
        }
    }

    #[test]
    fn every_local_preset_takes_no_key() {
        assert_eq!(LOCAL_PRESETS.len(), 4);
        for id in ["ollama", "lmstudio", "vllm", "llama-cpp"] {
            let p = LOCAL_PRESETS.iter().find(|p| p.id == id).unwrap();
            assert_eq!(p.auth, Some("none"), "{id}");
        }
        assert!(LOCAL_PRESETS.iter().all(|p| p.auth == Some("none")));
    }

    #[test]
    fn cloud_presets_have_unique_ids_and_expected_fields() {
        assert_eq!(CLOUD_PRESETS.len(), 3);
        let mut ids: Vec<&str> = CLOUD_PRESETS.iter().map(|p| p.id).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), CLOUD_PRESETS.len());
        let bedrock = cloud_preset("bedrock-api").unwrap();
        assert_eq!(
            (bedrock.name, bedrock.wire, bedrock.base_url, bedrock.auth),
            (
                "Amazon Bedrock (API Key)",
                "anthropic-messages",
                None,
                "api_key"
            )
        );
        assert_eq!(bedrock.env_vars, ["AWS_BEARER_TOKEN_BEDROCK"]);
        let vertex = cloud_preset("vertex-express").unwrap();
        assert_eq!(
            (vertex.name, vertex.wire, vertex.auth),
            ("Google Vertex AI (Express)", "google", "api_key")
        );
        assert_eq!(
            vertex.base_url,
            Some("https://aiplatform.googleapis.com/v1/publishers/google")
        );
        assert_eq!(vertex.env_vars, ["VERTEX_API_KEY"]);
        let azure = cloud_preset("azure-foundry").unwrap();
        assert_eq!(
            (azure.name, azure.wire, azure.base_url, azure.auth),
            ("Azure AI Foundry", "openai-responses", None, "api_key")
        );
        assert_eq!(azure.env_vars, ["AZURE_OPENAI_API_KEY"]);
        for p in &CLOUD_PRESETS {
            assert!(
                !p.id.is_empty() && !p.name.is_empty() && !p.wire.is_empty() && !p.auth.is_empty()
            );
            assert!(
                p.env_vars.iter().all(|v| !v.is_empty()
                    && v.chars()
                        .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')),
                "{}",
                p.id
            );
        }
    }

    #[test]
    fn vertex_express_endpoint_is_public_https_and_never_local() {
        let vertex = cloud_preset("vertex-express").unwrap();
        let url = vertex.base_url.unwrap();
        assert!(url.starts_with("https://"));
        let endpoint = Endpoint {
            url: url.to_owned(),
            source: Source::Shipped,
        };
        assert!(!endpoint.may_name_local(false));
        assert!(!endpoint.may_name_local(true));
        assert!(!is_local_preset(url));
    }

    #[test]
    fn an_unknown_cloud_preset_is_none() {
        assert!(cloud_preset("unknown").is_none());
        assert!(cloud_preset("").is_none());
        for p in &CLOUD_PRESETS {
            assert!(cloud_preset(p.id).is_some_and(|found| found == p));
        }
    }
}
