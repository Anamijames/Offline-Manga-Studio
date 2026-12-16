# DESIGN.md — Cute & Animated Manga Translator (Streamlit)

## 1. Visual Direction & Theme
- **Aesthetic:** Cozy Japanese Manga Studio / Pastel-Cyber Ink ("Kawaii Ink & Screentone").
- **Constraint:** 100% offline. Zero external Google Fonts, CDNs, or remote assets. Use system rounded fonts (`"Hiragino Maru Gothic ProN", "Quicksand", "Nunito", "Segoe UI Rounded", system-ui, sans-serif`).
- **Color Palette (`.streamlit/config.toml` & CSS):**
  - Background (`--ink`): `#121326` (Deep Midnight Indigo)
  - Card/Panel (`--panel`): `#1c1e3b` (Soft Plum-Slate)
  - Border (`--line`): `#35386b` (Muted Lavender-Ink)
  - Primary Accent (`--sakura`): `#ff7eb6` (Sakura Pink)
  - Secondary Accent (`--mint`): `#5ef2d6` (Matcha Mint)
  - Highlight (`--yuzu`): `#ffd166` (Yuzu Gold)
  - Text (`--paper`): `#f7f6ff` (Soft Cream-White)

## 2. Motion & Physics Rules
- **Spring Easing:** All hover and state transitions must use bouncy spring curves: `cubic-bezier(0.34, 1.56, 0.64, 1)` (overshoot bounce).
- **Ambient Motion:**
  - Hero background features slowly drifting manga halftone dots + floating subtle speech-bubble/sparkle shapes (`@keyframes floatSlow`).
  - Status chips have a gentle breathing pulse (`@keyframes pulseGlow`).
- **Tactile Micro-interactions:**
  - **Primary CTA Button:** Pill-shaped (`border-radius: 999px`), lifts and scales (`transform: translateY(-3px) scale(1.03)`) on hover, squishes (`scale(0.97)`) on active click.
  - **File Dropzone:** Dashed pastel border that pulses gently and expands on drag/hover.
  - **Metric Cards & Result Containers:** Staggered entrance (`fadeSlideUp`) when translation finishes; gentle lift + border glow on hover.
- **Loading / Pipeline State:** Replace generic progress bars with an animated "ink-pen / speech-bubble bouncing" progress indicator.
- **Accessibility:** Always wrap animations in `@media (prefers-reduced-motion: reduce)` to disable movement when requested.
