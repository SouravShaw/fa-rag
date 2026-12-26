"""
Framework-agnostic Python domain, repository, compute, and verification layer (Phase 1).

Serves CLI, FastAPI, LangGraph nodes, and MCP tools identically so SQL queries,
point-in-time (`as_of_date`) filters, corporate-action math, and verification logic
are never duplicated across layers.
"""
