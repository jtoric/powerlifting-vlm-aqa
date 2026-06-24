<#
.SYNOPSIS
    One-time setup: create an SSH key (if needed) and install it on the server so
    ssh/scp never ask for a password again.

.DESCRIPTION
    Run this ONCE per server. You enter the server password a single time (when the
    public key is copied over). After that, run_on_server.ps1 runs without any
    password prompts.

    Windows OpenSSH has no ssh-copy-id, so this script appends the public key to the
    server's ~/.ssh/authorized_keys manually.

.PARAMETER Remote
    SSH target, e.g. user@host.

.EXAMPLE
    .\setup_ssh_key.ps1 ubuntu@1.2.3.4
#>

param(
    [Parameter(Mandatory = $true)]
    [string]$Remote
)

$ErrorActionPreference = "Stop"

$keyPath = "$env:USERPROFILE\.ssh\id_ed25519"
$pubKeyPath = "$keyPath.pub"

# 1. Generate a key pair if one does not already exist.
if (Test-Path $pubKeyPath) {
    Write-Host ">> SSH key already exists at $keyPath - reusing it."
} else {
    Write-Host ">> Generating a new SSH key at $keyPath ..."
    # -N "" = no passphrase (so it is fully non-interactive afterwards).
    ssh-keygen -t ed25519 -f $keyPath -N '""' -C "mipropaper-benchmark"
}

# 2. Copy the public key to the server's authorized_keys.
#    This is the ONE time you enter the server password.
Write-Host ">> Installing public key on $Remote (enter the server password once)..."
$pubKey = Get-Content $pubKeyPath -Raw
# Ensure ~/.ssh exists with correct perms, then append the key (idempotent-ish:
# grep avoids adding a duplicate line on re-runs).
$remoteCmd = @"
mkdir -p ~/.ssh && chmod 700 ~/.ssh && touch ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys && grep -qxF '$($pubKey.Trim())' ~/.ssh/authorized_keys || echo '$($pubKey.Trim())' >> ~/.ssh/authorized_keys
"@
ssh $Remote $remoteCmd

# 3. Verify it works without a password.
Write-Host ">> Verifying key-based login (should NOT ask for a password)..."
ssh -o PasswordAuthentication=no -o BatchMode=yes $Remote "echo OK: key-based login works"

Write-Host ">> Done. You can now run:  .\run_on_server.ps1 $Remote"
