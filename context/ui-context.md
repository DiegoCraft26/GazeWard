# UI and interface context

Status: Active

## Visual direction and theme

Quiet, restrained Windows 11 native utility aesthetic with automatic light and dark mode following the OS theme (plus manual override in Diagnostics). Normal mode feels like a calm system tray popover: uncluttered, zero visual noise, instant status clarity. Diagnostics mode shifts to a dense, scannable engineering drawer/tab with monospace telemetry readouts and crisp data tables.

## Design tokens

Define semantic tokens in Blood (`desktop/ui/tokens.blood` or equivalent theme struct) and mirror the same values as CSS custom properties in `extension/src/popup.css`. Never hardcode raw hex colors inside widgets or popup components.

| Role | Token name | Light value | Dark value |
| --- | --- | --- | --- |
| Background | `--gw-bg` | `#F6F7F9` | `#121417` |
| Surface | `--gw-surface` | `#FFFFFF` | `#1B1F24` |
| Surface elevated | `--gw-surface-alt` | `#EDF0F4` | `#232931` |
| Primary text | `--gw-text` | `#11161D` | `#EEF2F6` |
| Muted text | `--gw-text-muted` | `#5A6573` | `#94A0B0` |
| Accent | `--gw-accent` | `#1D6F63` | `#35B09D` |
| Border | `--gw-border` | `#D8DFE8` | `#2E3640` |
| Error / Offline | `--gw-error` | `#C93B3B` | `#F06464` |
| Warning / Paused | `--gw-warn` | `#B87514` | `#E3A43B` |
| Success / Active | `--gw-success` | `#1E824C` | `#3CC47A` |
| Blur placeholder tint | `--gw-veil` | `rgba(24, 30, 38, 0.72)` | `rgba(12, 15, 20, 0.80)` |

## Typography and scale

| Role | Font or system family | Token or style |
| --- | --- | --- |
| Primary UI text | Segoe UI Variable / system sans-serif | 14px body, 12px caption, 16px section heading, 600 weight for headings |
| Monospace / telemetry | Cascadia Mono / Consolas / system mono | 12px tabular numerals (`tabular-nums`) for FPS, ms latency, IoU, and model hashes |

## Spacing, radius, and motion

- Spacing scale. 4px base grid (`4, 8, 12, 16, 24px`). Compact 12px padding in Normal view and extension popup; 16px panels in Diagnostics.
- Corner radius. 6px for buttons and inputs, 10px for cards and drawers, 999px for status pills and segmented switches.
- Motion. Instant or fast transitions (100 to 150 ms ease-out) for drawer toggles and mode switches. Never animate blur mask positions with sluggish easing (masks must snap to DOM/tracker coordinates immediately). Respect Windows reduced-motion settings.

## Component system and icons

- Desktop app (`desktop/`). Blood's first-party `pkg/ui` GPU-rendered controls (D3D12 on Windows) composed with semantic theme tokens.
- Browser extension (`extension/`). Lightweight semantic HTML + CSS custom properties with vanilla TypeScript state bindings (no React, no Tailwind runtime).
- Icons. Minimal 16px and 20px geometric inline SVG icons (1.75px stroke) for shield status, eye/veil state, pause, flag-miss, and diagnostics wrench.

## Layout patterns

### Desktop app: Normal view (default)

Compact vertical panel (~340px wide) showing only four everyday controls:

1. **Header bar.** App title (`GazeWard`), live status pill (`Active`, `Paused`, or `Offline`), and an icon button to expand the **Diagnostics** drawer/tab.
2. **Mode segmented switch.** `Strict` (all female subjects) vs `Standard` (non-modest attire), with one-line helper caption underneath.
3. **Primary actions row.** `Pause` button showing the active global hotkey (e.g., `Ctrl+Alt+P`) and a `Flag Miss` button that snapshots the latest frame into the local review queue with brief toast confirmation.
4. **Active context strip.** One line displaying the active target (e.g., `Edge: youtube.com` or `Overlay: vlc.exe`) plus a quick mute/allow toggle for that site or app.

### Desktop app: Diagnostics view (one-click drawer or tab)

Expanded layout (~840px wide) organized into four focused sections:

1. **Live telemetry strip.** Monospace cards for FPS, median/p95 inference latency (ms), active execution provider (`CPU / OpenVINO` vs `DirectML`), loaded `WardDet` model name/hash, and connected browser tabs.
2. **Engine controls.** Execution provider selector (with IoU parity warning badge on DirectML), blur radius slider, pre-blur timeout ms, and DXGI capture FPS cap.
3. **Rule manager.** Two clean lists for per-site browser rules (`Strict`, `Standard`, `Bypass`) and per-EXE desktop overlay allow-list (`vlc.exe`, `mpc-hc64.exe`, etc.).
4. **Missed-frame review queue.** Thumbnail grid of manually flagged crops (blurred by default until hovered/selected) with `Keep for Wave 2`, `Delete`, and `Export Queue Folder` actions.

### Browser extension popup (`extension/`)

Minimal 280px popup mirroring Normal view without Diagnostics clutter:

- Daemon connection dot (`Connected` / `Daemon Offline`).
- `Strict` / `Standard` segmented switch (synced with daemon).
- Per-site toggle (`Filter this site` / `Bypass this site`).
- `Pause` toggle and `Flag Miss` button.

### Fail-closed placeholder state (in-page)

When an image or video exceeds the ~150 ms pre-blur hold without a daemon verdict (for example daemon stopped):

- Render a neutral `--gw-veil` blurred box preserving the element's exact layout dimensions (zero layout shift).
- Show a subtle small corner pill (`GazeWard paused/offline` + `Reveal`) so the user can manually uncover any item in one click.

## Accessibility and interaction

- Keyboard navigation. Full Tab order across all controls in Normal view, Diagnostics, and extension popup; `Escape` closes Diagnostics drawer or modal dialogs; configurable global Pause hotkey.
- Contrast and sizing. Minimum 4.5:1 contrast for body text and 3:1 for controls and status indicators in both light and dark themes; minimum 32px click height on all interactive controls.
- Window bounds. Normal view minimum width 320px; Diagnostics minimum width 760px with vertical scroll inside rule lists and review queue (zero horizontal scroll).

## CLI or TUI output conventions

Status: Active (headless daemon diagnostics & smoke-test commands)

- Output streams. Write structured status/JSON diagnostics to `stdout` and error messages or startup warnings to `stderr`.
- Formatting. Support `--json` for machine-readable health checks (used by `SETUP.md` verification and automated tests), standard non-zero exit codes on failure, and `NO_COLOR` respect.
