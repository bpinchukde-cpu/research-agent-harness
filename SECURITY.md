# Security policy

## Supported versions

Only the latest commit on `main` receives fixes.

## Reporting a vulnerability

Do not open a public issue for a vulnerability. Use GitHub's private
vulnerability reporting: open the repository's **Security** tab and choose
**Report a vulnerability**. The maintainers answer in that advisory thread.

Include the backend (`macos` or `docker`), the Python version, the operating
system and the smallest task spec or script that shows the problem.

## In scope

A report is in scope when an agent, a research script or a task spec can do
one of these:

- make an attempt show `integrity: verified` when its sources, inputs or
  outputs differ from what the receipt binds;
- run code other than the committed tree of the task's commit;
- read or write outside what the backend's fence allows (see "Backends" in
  `README.md`), or reach the network from inside the fence;
- record `supported` through the MCP server, or exceed a cap the operator set;
- change a frozen task or its policy after creation, through the MCP server or
  from inside the fence, without the run refusing;
- hide a rerun attempt from the trial registry.

## Out of scope

- A hostile local user with the operator's account. The harness is not a
  security sandbox against such a user. This includes an agent with a shell
  that may write to the state directory: it can edit a task and compute the
  digest again, or record a review. The question the CLI asks before it records
  `supported` stops a slip, not such an agent.
- The methodology or statistics of a research result.
- Defects in Docker, `sandbox-exec`, Python or a dependency itself. Report
  those upstream. A harness setting that weakens one of them is in scope.
