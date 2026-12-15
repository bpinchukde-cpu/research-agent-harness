# Contributing

Issues and pull requests are welcome.

- For a larger change, open an issue first so we can agree on the approach.
- Run the tests before you open a pull request:

  ```bash
  python -m pip install --require-hashes -r requirements-test.lock
  python -m pytest
  ```

- A change that touches one of the guarantees under "What it guarantees" in
  the README needs a test that covers it.
- Do not report a vulnerability in a public issue. See [SECURITY.md](SECURITY.md).

Contributions are licensed under Apache-2.0, the license of this repository.
