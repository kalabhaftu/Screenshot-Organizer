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
| `Theme.bg-card` | `#111114` | Cards, secondary buttons, nav items, folder rows |
| `Theme.bg-hover` | `#1c1c21` | Hover state for cards, buttons, and nav rows |
| `Theme.bg-input` | `#0a0a0d` | Custom search input background |
| `Theme.bg-overlay` | `#000000d9` | Modal backdrop |
| `Theme.accent` | `#e4e4e7` | Monochrome primary actions and score badge |
| `Theme.accent-hover` | `#ffffff` | Primary button hover and high-emphasis values |
| `Theme.accent-text` | `#09090b` | High-contrast text/icon color on `Theme.accent` |
| `Theme.accent-subtle` | `#222228` | Solid neutral active pill and text selection |
| `Theme.text-primary` | `#f4f4f5` | Titles, filenames, primary values |
| `Theme.text-secondary` | `#a1a1aa` | Metadata labels, counts, OCR body text |
| `Theme.text-muted` | `#63636e` | Section headers, placeholders, dates, result count |
| `Theme.border` | `#1e1e24` | `1px` hairline dividers and resting borders |
| `Theme.border-strong` | `#3e3e48` | Hover, focus, and active borders |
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
- `SearchIcon`, `FolderIcon`, `ImagePlaceholderIcon`, `RefreshIcon`, `PlusIcon`, `CloseIcon`, `TrashIcon`, `CopyIcon`, `LayersIcon`, `CpuIcon`, `SlidersIcon`, `ActivityIcon`, `SunMoonIcon`, `ChevronLeftIcon`, `ChevronRightIcon`, `SidebarIcon`.
- Do not place generic 4-rectangle window icons next to the brand title.

## 5. Layout, Responsiveness & Z-Order
- **Window Sizing**: `min-width: 760px`, `min-height: 520px`, `preferred-width: 1024px`, `preferred-height: 680px` (persisted via `WindowState` in `AppConfig`).
- **Top Bar**: `48px` height, `12px` horizontal padding, includes `SidebarIcon` toggle (`sidebar-open`), clean brand title, navigation tabs, responsive search bar (`min-width: 110px`, `max-width: 420px`, `horizontal-stretch: 1`), and theme toggle.
- **Hideable Left Sidebar**: `216px` width when `sidebar-open` is true, `10px` padding, `6px` spacing, separated from content by a `1px` `Theme.border` divider.
- **Scrollable Content Views**: Every `ScrollView` tab (`Indexing`, `Duplicates`, `Models`, `Settings`) binds its inner `VerticalLayout` `width: <scroll>.visible-width` so content wraps cleanly with zero horizontal scrolling.
- **Main Grid**: `16px` padding, `12px` spacing on `Theme.bg-primary`.
- **ScreenshotCard**: `200px x 216px`, `8px` radius, `1px` border, `154px` thumbnail well + `1px` `Theme.border` separator + metadata footer.
- **Z-Order (Slint declaration order)**: Base layout -> `show-preview` modal (`90% x 94%`, `10px` radius, `308px` inspector) -> `confirm-delete-visible` dialog (topmost).
