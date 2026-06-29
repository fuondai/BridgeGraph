from urllib.parse import urlparse

import yaml


REQUIRED_EVENT_FIELDS = {"incident_id", "category", "timestamp", "nodes", "sources"}
REQUIRED_NODE_FIELDS = {"node_id"}


def load_events(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if isinstance(payload, dict):
        if "incidents" in payload:
            payload = payload["incidents"]
        elif "events" in payload:
            payload = payload["events"]
    if not isinstance(payload, list):
        raise ValueError("provenance input must be a list or contain an incidents/events list")
    return payload


def source_host(source) -> str:
    if isinstance(source, dict):
        source = source.get("url") or source.get("uri") or source.get("host")
    parsed = urlparse(str(source))
    host = parsed.netloc or parsed.path.split("/")[0]
    return host.lower().removeprefix("www.")


def validate_events(
    events: list[dict],
    min_incidents: int = 1,
    min_categories: int = 1,
    two_source_required: bool = True,
) -> dict:
    errors: list[str] = []
    categories = set()
    node_count = 0
    for idx, event in enumerate(events):
        if not isinstance(event, dict):
            errors.append(f"event[{idx}] is not a mapping")
            continue
        missing = REQUIRED_EVENT_FIELDS - set(event)
        if missing:
            errors.append(f"event[{idx}] missing fields: {', '.join(sorted(missing))}")
            continue
        categories.add(str(event["category"]))
        nodes = event["nodes"]
        if not isinstance(nodes, list) or not nodes:
            errors.append(f"event[{idx}] nodes must be a non-empty list")
        else:
            node_count += len(nodes)
            for node_idx, node in enumerate(nodes):
                if not isinstance(node, dict):
                    errors.append(f"event[{idx}].nodes[{node_idx}] is not a mapping")
                    continue
                missing_node = REQUIRED_NODE_FIELDS - set(node)
                if missing_node:
                    errors.append(
                        f"event[{idx}].nodes[{node_idx}] missing fields: {', '.join(sorted(missing_node))}"
                    )
        hosts = {source_host(source) for source in event["sources"]}
        hosts.discard("")
        if two_source_required and len(hosts) < 2:
            errors.append(f"event[{idx}] must cite at least two independent source hosts")
    if len(events) < min_incidents:
        errors.append(f"incident count {len(events)} is below required minimum {min_incidents}")
    if len(categories) < min_categories:
        errors.append(f"category count {len(categories)} is below required minimum {min_categories}")
    return {
        "valid": not errors,
        "errors": errors,
        "incident_count": len(events),
        "category_count": len(categories),
        "node_count": node_count,
    }
