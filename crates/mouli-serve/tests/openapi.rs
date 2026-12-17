//! docs/openapi.yaml, docs/API.md and the server's routes must list the same calls, so none of the
//! three is left behind when a call is added.

use std::collections::BTreeSet;

const OPENAPI: &str = include_str!("../../../docs/openapi.yaml");
const API_MD: &str = include_str!("../../../docs/API.md");
const API_RS: &str = include_str!("../src/api.rs");
const AGENT_RS: &str = include_str!("../src/agent.rs");

/// `GET /v1/models` style calls written in backticks in API.md (the chat page `GET /` is not part
/// of the API).
fn calls_in_markdown() -> BTreeSet<(String, String)> {
    let mut out = BTreeSet::new();
    for span in API_MD.split('`').skip(1).step_by(2) {
        for part in span.split(", ") {
            let mut it = part.split_whitespace();
            if let (Some(m), Some(p), None) = (it.next(), it.next(), it.next()) {
                if ["GET", "POST", "DELETE", "PUT"].contains(&m) && p.starts_with('/') && p != "/" {
                    out.insert((m.to_string(), p.to_string()));
                }
            }
        }
    }
    out
}

/// The `paths:` of the OpenAPI file: a path at two spaces of indent, its methods at four.
fn calls_in_openapi() -> BTreeSet<(String, String)> {
    let mut out = BTreeSet::new();
    let mut in_paths = false;
    let mut path = String::new();
    for line in OPENAPI.lines() {
        if line == "paths:" {
            in_paths = true;
            continue;
        }
        if in_paths && !line.starts_with(' ') && !line.is_empty() {
            break;
        }
        if let Some(p) = line.strip_prefix("  /").and_then(|r| r.strip_suffix(':')) {
            path = format!("/{p}");
        } else if let Some(m) = line.strip_prefix("    ").and_then(|r| r.strip_suffix(':')) {
            if ["get", "post", "delete", "put"].contains(&m) && !path.is_empty() {
                out.insert((m.to_uppercase(), path.clone()));
            }
        }
    }
    out
}

#[test]
fn the_openapi_file_and_the_prose_list_the_same_calls() {
    let (md, yaml) = (calls_in_markdown(), calls_in_openapi());
    assert!(
        md.len() >= 14,
        "found only {} calls in API.md: {md:?}",
        md.len()
    );
    let only_md: Vec<_> = md.difference(&yaml).collect();
    let only_yaml: Vec<_> = yaml.difference(&md).collect();
    assert!(
        only_md.is_empty(),
        "in API.md but not openapi.yaml: {only_md:?}"
    );
    assert!(
        only_yaml.is_empty(),
        "in openapi.yaml but not API.md: {only_yaml:?}"
    );
}

#[test]
fn every_path_in_the_file_is_one_the_server_answers() {
    for (_, path) in calls_in_openapi() {
        if let Some(rest) = path.strip_prefix("/v1/agent/") {
            // The agent's routes are matched by segment: `sessions`, `jobs`, `approvals`.
            let first = rest.split('/').next().unwrap_or("");
            assert!(
                AGENT_RS.contains(&format!("\"{first}\"")),
                "{path}: the agent does not route `{first}`"
            );
            continue;
        }
        // `/v1/models/{id}` is matched by its prefix.
        let literal = path.split('{').next().unwrap_or(&path);
        assert!(
            API_RS.contains(&format!("\"{literal}")),
            "{path}: api.rs never mentions {literal:?}"
        );
    }
}

#[test]
fn every_reference_in_the_file_points_at_something_defined() {
    let defined: BTreeSet<String> = {
        let mut set = BTreeSet::new();
        let mut section = "";
        for line in OPENAPI.lines() {
            if line == "  schemas:" {
                section = "schemas";
            } else if line == "  responses:" {
                section = "responses";
            } else if line == "  securitySchemes:" {
                section = "";
            }
            if let Some(name) = line.strip_prefix("    ").and_then(|r| r.strip_suffix(':')) {
                if !section.is_empty() && !name.contains(' ') {
                    set.insert(format!("#/components/{section}/{name}"));
                }
            }
        }
        set
    };
    for r in OPENAPI.split("$ref: '").skip(1) {
        let target = r.split('\'').next().unwrap_or("");
        assert!(defined.contains(target), "{target} is not defined");
    }
}
