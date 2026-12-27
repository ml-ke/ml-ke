---
name: linux-host-compromise-triage
description: Use when reviewing a Linux host for compromise.
category: security
platforms: [linux]
triggers:
  - "check this computer for signs of compromise"
  - "is my machine hacked"
  - "suspicious background processes"
  - "anything phoning home"
  - "security review of this host"
  - "what is listening on this box"
toolsets: [terminal, file, delegation]
version: 1.0.0
author: Hermes Agent
license: MIT
metadata:
  hermes:
    tags: [security, forensics, incident-response, linux]
    related_skills: [oss-forensics, mvt-android-compromise-assessment]
---

# Linux host compromise triage

Read-only triage of a live Linux box: what runs, what it talks to, what survives a reboot, and what was modified. Ubuntu/Debian flavoured; swap the package step for other distros.

## When to Use

- The user asks whether this machine is compromised, hacked, phoning home, or running something suspicious in the background.
- A periodic security review of a personal or dev machine, especially when a previous review exists to diff against.
- After installing an unfamiliar app, browser extension, or CLI tool, or before handing the machine to someone else.

## Rules that always apply

1. **Read-only.** No installs, no service restarts, no killing processes, no config edits, no log clearing. The only writes are the raw collection directory and the report.
2. **Nothing leaves the machine.** No sample uploads to reputation services, no pasting file contents into third-party APIs. Resolving peer addresses through DNS or WHOIS is fine.
3. **Evidence per finding.** Every claim carries the command and its real output excerpt. "Not present in the retained logs" is not the same as "did not happen" — say which one you mean.
4. **Privileged reads:** this host already has a non-interactive privilege wrapper at `~/.local/bin/sudox`. Use it as the prefix for privileged commands; never ask the user for a password again. If it fails, print the commands for them to run.
5. **Diff against the last review first.** Recurring hosts have earlier reports under `~/Dev/REPORTS/`. Read the newest, re-check each old finding, then hunt only for what is new since that date.
6. **Deliver twice:** full markdown under `~/Dev/REPORTS/<host>-triage-<YYYY-MM-DD>/`, then a summary plus the file pushed to Telegram. Telegram clips at 4096 chars, so summary as body and the document as an attachment.

Throughout, `$P` means that privilege wrapper.

## Procedure

### 0. Baseline

```
date -Is; uptime; hostnamectl; uname -a; id; systemd-detect-virt
ls ~/Dev/REPORTS | tail -20
```

Record the OS generation: Ubuntu point releases change what is normal (see `references/ubuntu-expected-state.md`), and a distro transition makes previously impossible-looking binaries expected.

### 1. Network posture

```
$P ss -tulpn
$P ss -tunap state established
ip -brief addr; ip route; ip neigh
resolvectl status
$P ufw status verbose; $P nft list ruleset | head -40
```

Every listener must map to a process confirmed in step 2. A wildcard bind (`0.0.0.0` / `[::]`) for anything not deliberate is a finding; loopback-only is the norm for agent gateways, dev databases and adb. Attribute each external peer before judging it: reverse DNS, then ASN and organisation (Team Cymru DNS lookup of the reversed address). 443 to Cloudflare/AWS/Fastly/Telegram is what browsers and AI CLIs do; an unknown VPS ASN on a non-standard port is a finding.

### 2. Process provenance

```
ps -eo pid,ppid,user,lstart,etimes,pcpu,pmem,stat,comm,args:120 --sort=-pcpu
ls -l /proc/*/exe | grep deleted
```

For every unique executable, prove ownership: package database (`dpkg -S <path>`), snap, vendor directory under `/opt`, or user-managed (dot-directories in the home, language toolchains, agent runtime). Flag: executable under `/tmp`, `/var/tmp` or `/dev/shm`; deleted executable; process name not matching its binary; a shell with a socket on stdin or stdout (reverse shell shape); an unowned binary holding a socket; ps count vs /proc count delta (threads, not hidden pids).

Expected AI/dev background stack for this user: Hermes gateway, opencode plus its pty helper, mistral vibe and its app server, Brave, snap apps, wsdd (gvfs SMB discovery), avahi, localsearch, docker (may hold zero containers), adb server on loopback.

### 3. Persistence surface

```
systemctl list-unit-files --state=enabled --no-pager
systemctl --user list-unit-files --state=enabled --no-pager
systemctl list-timers --all --no-pager
crontab -l; ls -la /etc/cron.{d,hourly,daily,weekly,monthly}
grep -vE '^#|^$' /etc/crontab; $P ls -la /var/spool/cron/crontabs/
ls -la ~/.config/autostart /etc/xdg/autostart
grep -H '^Exec=' ~/.local/share/applications/*.desktop
```

Also check, by reading rather than executing: the loader preload file (must not exist), SSH trust material in the user's key directory, every drop-in in the privilege include directory (content plus mode — a passwordless-all rule is root equivalence, and a backup copy whose name contains a dot is skipped by the parser yet still one rename away), kernel module list, and container runtimes (running containers, images, networks). Files under the systemd unit directories newer than the last review are candidates.

### 4. Accounts and privilege

```
getent passwd
getent group
$P passwd -Sa
$P -l -U "$USER"
```

A fresh mtime on the account database is not automatically tampering: unattended upgrades and package postinst scripts create system users. Correlate the timestamp with the package history log and the journal before calling it account tampering.

Rank by root equivalence, not novelty: passwordless-all rules, container-daemon group membership, extra uid-0 accounts, writable copies of the privilege policy. Those outrank every "odd-looking process" finding.

### 5. Filesystem artifacts

```
find /tmp /var/tmp /dev/shm -xdev -type f \( -perm -u+x -o -name '*.sh' -o -name '*.py' \) -printf '%TY-%Tm-%Td %10s %p\n'
find / -xdev \( -perm -4000 -o -perm -2000 \) -type f -printf '%m %u %p\n'
getcap -r /usr/bin /usr/sbin /usr/lib /opt ~/.local/bin
find /etc -xdev -type f -newermt <last review> -printf '%TY-%Tm-%Td %TH:%TM %p\n'
```

Map each setuid/setgid entry to a package; anything unowned, or outside a vendor browser sandbox directory, deserves an explanation.

### 6. Integrity and boot chain

```
$P dpkg -V libc6 coreutils bash sudo-rs systemd passwd util-linux cron apt dpkg curl ca-certificates
$P dpkg --audit
cat /proc/sys/kernel/tainted; cat /sys/kernel/security/lockdown; mokutil --sb-state
ls -la /etc/initramfs-tools/hooks /etc/initramfs-tools/conf.d; cat /proc/cmdline
stat -c '%y' /etc/ld.so.cache; ls /etc/ld.so.conf.d
$P bpftool prog list | head -40
```

Changed conffiles are normal drift; a modified binary is the serious case. Flag eBPF programs not owned by systemd or a container runtime.

### 7. Logs

```
journalctl --since <last review> -o short-iso | grep -Ei 'useradd|userdel|usermod|groupadd|Failed password|authentication failure|Invalid user'
journalctl _COMM=sudo --since <last review>
journalctl _COMM=sudo-rs --since <last review>
tail -200 /var/log/apt/history.log
```

State the journal and auth-log retention window as a gap: absence of an event older than retention proves nothing.

### 8. Browser, dev tools, agent surface

- Extensions: parse each manifest under the browser profile's extensions directory — name plus permissions; broad host access combined with debugging or request interception on an unrecognised extension is the finding.
- Toolchains: `npm ls -g --depth=0`, `pip list --user`, `uv tool list`, `cargo install --list`.
- Hermes: hooks, plugins and MCP entries in the config; cron job names and schedules; installed plugin directories.
- Package sources: apt source lists and keyrings, flatpak remotes, snap publishers.

### 9. Parallel deep pass

One `delegate_task` call with four read-only analysts: (a) process provenance, (b) network egress plus peer attribution, (c) logs and accounts, (d) integrity, persistence and the browser/agent surface. Give each child the prior report path, the wrapper rule, an explicit read-only mandate (no installs, restarts, uploads or scanning other hosts), a fixed findings path under the report directory, and the expected-benign list so it clears items instead of re-litigating them. Child summaries are self-reports: spot-check every critical claim before it enters the report.

### 10. Report

1. Bottom line: clean / findings / inconclusive, with confidence.
2. Severity table (Critical/High/Medium/Low) with the live risk in one line each.
3. One subsection per finding: command, output excerpt, why it matters.
4. **Checked and clean** — an explicit list, so the reader sees the blind spots were covered.
5. Gaps and limits: log retention, no EDR, no off-box telemetry, firewall and VPN state.
6. Remediation ordered so the last working privilege path is never removed before its replacement is verified (validate the policy parses before dropping the rule that let you in).

## Pitfalls

- **Never run whole-tree scans.** Recursive capability lookup from root, `find /` without `-xdev`, or a recursive grep over the home directory stalls for minutes on a large disk and eats the tool timeout. Scope to standard directories and wrap slow commands in `timeout`.
- **Never dump raw `ps aux`.** Long `python -c` command lines from agent runtimes are thousands of characters each and flood the context. Use a truncated argument column and inspect specific pids.
- **Ubuntu 24.10+ ships sudo-rs.** The `sudo` symlink resolves through alternatives into `/usr/lib/cargo/bin`, with the classic implementation kept alongside as `sudo.ws`. A setuid binary under `/usr/lib/cargo` is expected there, not an implant — confirm with the version string and package database.
- **`/etc/pam.d/common-*` are generated** by `pam-auth-update` and have no package owner, so an ownership lookup misses. Compare module lines against the distro default instead of treating the miss as tampering.
- **A policy backup inside the include directory is inert only because the parser skips names containing a dot.** It is still one rename from passwordless root; report it as latent.
- **Container-daemon group membership is equivalent to root**, as is any passwordless-all rule or extra uid-0 account. Rank those above cosmetic oddities.
- **Do not call a 443 connection malicious without ASN attribution.** Browsers, Telegram and AI CLIs hold dozens of Cloudflare/AWS sockets open legitimately.
- **A file owned by an unprivileged uid is not automatically that account's activity.** Check `dpkg -S <path>` first: third-party `.deb`s (Twilio CLI is one) ship whole trees owned by the packager's uid, so `/usr/lib/<vendor>` can be uid 1001 while dpkg owns it and `dpkg -V` verifies clean. The finding is a boundary violation (uid 1001 can rewrite a root-PATH binary), not evidence the account was used. Fix with `chown -R root:root`, and re-check after the next package upgrade because the vendor ownership returns.
- **`lastlog` is empty and `last` is often absent on Ubuntu 26.04** (wtmpdb transition). Establish "never logged in" from `wtmp`/`btmp`/PAM session records, not from `lastlog`, and say so.
- **Do not attribute a fresh `/etc/passwd` mtime to tampering before checking the snap path.** `snap install lxd` runs `useradd lxd` seconds later; the journal line names the account, the uid and the shell.
- **Judge background network activity by owner, direction and volume, not socket count.**

## Files

- `references/ubuntu-expected-state.md` — what is normal on Ubuntu 24.04/26.04 desktops and how to confirm each item quickly.
