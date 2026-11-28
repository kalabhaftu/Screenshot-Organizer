# Screenshot Organizer (Rust + Slint) — Agent & Developer Rules

These rules apply to the Rust workspace at the repository root (`Cargo.toml`, `src/`, `ui/`, `tests/`).

## 1. Architecture & Separation Principles
- **Headless Core (`src/db/`, `src/models/`, `src/processing/`, `src/indexing/`, `src/search/`, `src/ai/`, `src/services/`, `src/utils/`)**: Keep all SQLite database queries and schema, file scanning, perceptual/SHA hashing, thumbnail generation, OCR, embeddings, search ranking, and `AppService` orchestration decoupled from Slint UI toolkit types.
- **Desktop Host (`src/main.rs` & `ui/`)**: `src/main.rs` owns the `MainWindow` Slint instance, model conversions (`GridItem`, `FolderItem`), native file dialogs (`rfd`), shell file/explorer actions (`open`), and background thread coordination. `ui/` owns all presentation and layout in Slint.
- **Real Behavior Over Stubs**: Never silently strip or stub out indexing, OCR, embedding, or search logic to make a build pass. Keep heavy work (folder scanning, OCR, embedding generation, full-resolution image decoding) off the UI first-paint and event-loop path.

## 2. Test Organization (Strict Separation)
- **No Inline Test Code in Production Modules**: Do NOT place new `#[cfg(test)] mod tests`, test fixtures, or test-only hooks inside functional `.rs` files in `src/`.
- **Dedicated Test Locations**:
  - Unit and integration tests belong in `tests/` (e.g., `tests/unit_tests.rs`, `tests/integration_tests.rs`).
- Expose clean public APIs when tests need observability; never leave dead test helpers or `#[allow(dead_code)]` shims behind.

## 3. Code Quality, Design System & Zero Warnings
- **Design System Compliance**: All Slint UI additions and edits under `ui/` must follow [`DESIGN.md`](DESIGN.md) — use `Theme` tokens from `ui/main.slint` (AMOLED `#000000` primary canvas, near-black elevated surfaces, `1px` hairline borders), use crisp monochrome vector `Path` icons (never emojis in the UI), use custom-styled `TextInput` controls rather than mismatched native Windows `LineEdit` widgets, and preserve `MainWindow` properties and callbacks. Do not hardcode off-palette hex colors or ad-hoc spacing.
- Fix compiler and Slint LSP warnings at the source (e.g., remove unused `std-widgets.slint` imports, migrate deprecated Slint properties) rather than suppressing them with attributes.
- Avoid duplicating UI components, icon definitions, or search/indexing mutation paths across callbacks and services.

## 4. Commit, Changelog & Release Standards
- **Commit Message Format**: Every commit touching the Rust workspace must use a clear, descriptive, multi-part message:
  - **Subject line**: `<type>(<scope>): <imperative summary>` (e.g., `feat(ui): switch to AMOLED black theme and custom search bar`). Keep under 72 characters.
  - **Body**: Explain **why** the change was made, **what** root causes or architectural behaviors changed, which files/components were affected, and any user-visible impact (defaults, shortcuts, UI layout). Use concise bullet points for multi-part changes.
  - **Verification**: State exact checks executed after the final edit (`cargo test --offline`, `cargo check --all-targets`, `cargo build --release`).
- **Changelog Discipline (`CHANGELOG.md`)**: Log user-facing feature changes and bug fixes in `CHANGELOG.md` under the release version — do **not** clutter `CHANGELOG.md` with internal refactors or routine chore changes.
- **Consistent Versioning**: Keep semantic versions synchronized across `Cargo.toml`, `CHANGELOG.md`, and git tags.

## 5. Verification Checklist
Before declaring work finished on changes to the workspace:
1. Verify no new inline `#[cfg(test)]` blocks were added to functional files in `src/`.
2. Verify the Slint UI compiles cleanly (`cargo check --offline` / `build.rs` or `slint-viewer`).
3. Run `cargo test` (or `cargo test --offline` when working offline).
4. Build Debug (`cargo build`) and Release (`cargo build --release`) when preparing a release.
