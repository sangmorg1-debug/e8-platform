# Contributing to E8

Thank you for contributing to the E8 compiler platform!

## RFC Process & Architectural Decisions

We use RFCs and ADRs to govern structural design decisions:

### RFC Lifecycle States

```
Draft -> Discussion -> Accepted -> Implemented -> Released -> Superseded
```

*   **Draft**: Proposal is being written and sketched.
*   **Discussion**: RFC is opened for community and maintainer review.
*   **Accepted**: The RFC is approved by maintainers. An Architecture Decision Record (ADR) is logged in `e8-spec/adrs/`.
*   **Implemented**: The code implementing the RFC is merged.
*   **Released**: The feature is shipped in a versioned release.
*   **Superseded**: The architecture is replaced by a newer RFC.

## Code Standards
*   Ensure all new classes and symbols are exported in package `__init__.py` files.
*   Production modules must not depend on `research/` or `tests/`.
