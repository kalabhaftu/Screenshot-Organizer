# Screenshot Organizer — Design System (`DESIGN.md`)

This document defines the visual language, color tokens, typography, iconography, and layout geometry for all Slint UI under `ui/`.

## 1. Design Philosophy
- **Serious Desktop Utility**: High-contrast, distraction-free interface built for rapid visual scanning and search of screenshots.
- **AMOLED-First**: True `#000000` primary canvas with restrained near-black elevated surfaces and `1px` hairline borders.
- **Zero Emojis**: Never use Unicode emojis (`📷`, `🔍`, `📁`, `🔄`, etc.) in the UI. All icons must be crisp, resolution-independent monochrome Slint `Path` vectors.
- **No Native Widget Mismatch**: Never use `std-widgets.slint` `LineEdit` (which renders Windows-native light/fluent chrome). Use custom `TextInput` inside styled `Theme.bg-input` containers.

## 2. Color Palette (`Theme` in `ui/main.slint`)
All colors must reference `Theme.*` tokens—never hardcode off-palette hex values in components:

| Token | Hex | Role |
|---|---|---|
| `Theme.bg-primary` | `#000000` | Main content canvas and modal image stage |
| `Theme.bg-secondary` | `#070709` | Top bar, left sidebar, preview details panel |
| `Theme.bg-surface` | `#0b0b0e` | Card thumbnail well / inset media container |
| `Theme.bg-card` | `#0e0e12` | Cards, secondary buttons, nav items, folder rows |
| `Theme.bg-hover` | `#17171d` | Hover state for cards, buttons, and nav rows |
| `Theme.bg-input` | `#0a0a0d` | Custom search input background |
| `Theme.bg-overlay` | `#000000d9` | Modal backdrop |
| `Theme.accent` | `#3b82f6` | Primary actions, active focus ring, score badge |
| `Theme.accent-hover` | `#60a5fa` | Primary button hover, matched-text highlight |
| `Theme.accent-subtle` | `#3b82f626` | Text selection highlight |
| `Theme.text-primary` | `#f4f4f5` | Titles, filenames, primary values |
| `Theme.text-secondary` | `#a1a1aa` | Metadata labels, counts, OCR body text |
| `Theme.text-muted` | `#63636e` | Section headers, placeholders, dates, result count |
| `Theme.border` | `#1c1c22` | `1px` hairline dividers and resting borders |
| `Theme.border-strong` | `#2c2c35` | Hover borders, modal frame, badge outline |
| `Theme.success` | `#22c55e` | Indexed count, `OCR` badge text |
| `Theme.warning` | `#f59e0b` | Pending count |
| `Theme.error-color` | `#ef4444` | Failed count |

## 3. Typography & Hierarchy
- **App Title**: `14px`, weight `600`, `letter-spacing: 0.2px`, `Theme.text-primary`.
- **Section Headers** (`LIBRARY`, `FOLDERS`, `INDEXING`, `DETAILS`, `LOCATION`, `EXTRACTED TEXT`): `10px`, weight `600`, uppercase, `letter-spacing: 1.2px`, `Theme.text-muted`.
- **Controls & Body**: `12px` (weight `500`–`600` for buttons/nav, `400` for inputs and metadata values).
- **Card Metadata**: `11px` weight `500` filename (`overflow: elide`), `10px` date, `9px` matched-text snippet.
- **Badges**: `OCR` (`9px`, weight `600`, `letter-spacing: 0.5px`), relevance score (`10px`, weight `600`).

## 4. Vector Iconography
All icons inherit `Path` on a `16x16` viewbox with `fill: transparent`, `stroke-line-cap: round`, `stroke-line-join: round`, and `1.2px`–`1.8px` stroke width:
- `SearchIcon` (`14x14`), `GridIcon` (`13x13`–`14x14`), `FolderIcon` (`13x13`), `ImagePlaceholderIcon` (`28x28`), `RefreshIcon` (`13x13`), `PlusIcon` (`13x13`), `CloseIcon` (`10x10`–`12x12`).

## 5. Layout & Component Geometry
- **Top Bar**: `52px` height, `16px` horizontal padding, separated from content by a `1px` `Theme.border` divider.
- **Custom Search Bar**: `460px` width, `34px` height, `6px` radius, `1px` border (`Theme.border` resting, `Theme.border-strong` hover, `Theme.accent` focused), `SearchIcon`, `TextInput` (`single-line: true`) with custom placeholder `Text`, and inline `CloseIcon` clear button when non-empty.
- **Left Sidebar**: `224px` width, `12px` padding, `8px` vertical spacing, separated from grid by a `1px` `Theme.border` divider.
- **Main Grid**: `16px` padding, `12px` spacing on `Theme.bg-primary`.
- **ScreenshotCard**: `200px x 216px`, `8px` radius, `1px` border, `154px` thumbnail well + `1px` `Theme.border` separator + metadata footer.
- **Preview Modal**: `90% x 94%` centered panel, `10px` radius, `1px` `Theme.border-strong`, `Theme.bg-primary` image stage + `1px` divider + `308px` details sidebar.
