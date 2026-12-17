# Security and Private Infrastructure

This repository does not contain live API credentials, SSH credentials,
passwords, private keys, remote server addresses, SSH tunnel configuration,
or private deployment configuration.

Authentication credentials required for live inference are read only from
local environment variables and are intentionally excluded from version
control.

The repository is designed so that the paper's reported statistical analyses
can be reproduced from frozen prediction artifacts without access to the
authors' private inference infrastructure.

Localhost addresses such as `127.0.0.1` refer only to the user's local machine
or private forwarding environment and do not reveal the authors' remote
infrastructure.

Private infrastructure details are outside the scope of this reproducibility
repository.

Before creating a public release, run:

    python reproducibility/security_audit.py

The expected result is:

    SECURITY AUDIT PASSED
