"""Metadata relevant to applicability, without sending vector internals to a model."""

POLICY_FIELDS = (
    "document_id",
    "version_id",
    "title",
    "effective_from",
    "effective_to",
    "jurisdiction",
    "scope",
    "supersedes_version_id",
    "authority",
    "authority_provenance",
    "effective_date_provenance",
)


def policy_metadata(source):
    version = source["metadata"].get("version", {})
    return {key: version[key] for key in POLICY_FIELDS if version.get(key) is not None}
