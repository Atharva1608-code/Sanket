---
name: "Sanket Design System"
description: "A calm, welcoming, soft-dark assistive interface for real-time ASL communication with high-contrast teal, warm amber, and coral accents."
---

## Overview

Sanket ("Sign in. Words out.") is an assistive communication web app designed for non-technical users—deaf and hard-of-hearing signers, hearing conversation partners, students, and live demo audiences. The visual direction pairs a **soft dark navy canvas** with **slightly lighter slate-navy cards** so the live camera feed and signing illustrations stand out effortlessly without harsh glare.

The personality is **calm, welcoming, and trustworthy**—never technical. Every screen centers on one clear primary action, generous 16px+ body typography, large 48–56px recognition results readable from across a desk or projector, and plain-language feedback that pairs color with an icon and clear words.

## Colors

The palette uses a **deep navy** foundation so video and hand shapes remain the visual focal point, paired with a **calm teal** primary action color, a **warm amber** highlight for active focus and helpful suggestions, and **soft coral** reserved strictly for gentle problem states.

- **Primary (Teal):** Guides the main action on every screen (Start camera, Play, Record my sign).
- **Secondary (Warm Amber):** Highlights active steps, certainty cues, and Name Helper suggestions.
- **Error / Coral:** Signals camera or connection issues gently, always paired with an icon and clear next step.
- **Surface Hierarchy:** Steps outward from deep navy (`surface` `#0C1321`) to sidebar (`surface-container-low` `#151B2A`), cards (`surface-container` `#19202E`), and elevated controls (`surface-container-high` `#232A39`).

```yaml
colors:
  primary: "#4FDBC8"
  on-primary: "#003731"
  primary-container: "#14B8A6"
  on-primary-container: "#00201C"
  secondary: "#FFB95F"
  on-secondary: "#2A1700"
  secondary-container: "#EE9800"
  on-secondary-container: "#2A1700"
  error: "#FF8796"
  on-error: "#400010"
  error-container: "#67001F"
  on-error-container: "#FFDADC"
  background: "#0C1321"
  on-background: "#FFFFFF"
  surface: "#0C1321"
  surface-dim: "#070E1C"
  surface-bright: "#323949"
  surface-container-lowest: "#070E1C"
  surface-container-low: "#151B2A"
  surface-container: "#19202E"
  surface-container-high: "#232A39"
  surface-container-highest: "#2E3544"
  on-surface: "#FFFFFF"
  surface-variant: "#263330"
  on-surface-variant: "#C0C6DA"
  outline: "#859490"
  outline-variant: "#2E3544"
```

## Typography

A friendly, highly legible system-style sans-serif pairing ensures effortless scanning at a glance or from a distance. **Wix Madefor Display** gives headings and large recognized text warmth and clarity, while **Instrument Sans** keeps body copy, tips, and controls crisp at 16px and above.

```yaml
typography:
  display-lg:
    fontFamily: "Wix Madefor Display"
    fontSize: 56px
    fontWeight: 700
    lineHeight: 64px
    letterSpacing: -0.5px
  display-lg-mobile:
    fontFamily: "Wix Madefor Display"
    fontSize: 32px
    fontWeight: 700
    lineHeight: 40px
    letterSpacing: -0.25px
  display-md:
    fontFamily: "Wix Madefor Display"
    fontSize: 48px
    fontWeight: 700
    lineHeight: 56px
    letterSpacing: -0.25px
  display-md-mobile:
    fontFamily: "Wix Madefor Display"
    fontSize: 28px
    fontWeight: 700
    lineHeight: 36px
    letterSpacing: -0.25px
  headline-lg:
    fontFamily: "Wix Madefor Display"
    fontSize: 32px
    fontWeight: 700
    lineHeight: 40px
    letterSpacing: -0.25px
  headline-md:
    fontFamily: "Wix Madefor Display"
    fontSize: 24px
    fontWeight: 600
    lineHeight: 32px
    letterSpacing: 0px
  headline-sm:
    fontFamily: "Wix Madefor Display"
    fontSize: 20px
    fontWeight: 600
    lineHeight: 28px
    letterSpacing: 0px
  title-lg:
    fontFamily: "Instrument Sans"
    fontSize: 20px
    fontWeight: 600
    lineHeight: 28px
    letterSpacing: 0px
  title-md:
    fontFamily: "Instrument Sans"
    fontSize: 18px
    fontWeight: 600
    lineHeight: 26px
    letterSpacing: 0px
  body-lg:
    fontFamily: "Instrument Sans"
    fontSize: 18px
    fontWeight: 400
    lineHeight: 28px
    letterSpacing: 0px
  body-md:
    fontFamily: "Instrument Sans"
    fontSize: 16px
    fontWeight: 400
    lineHeight: 24px
    letterSpacing: 0px
  label-lg:
    fontFamily: "Instrument Sans"
    fontSize: 16px
    fontWeight: 600
    lineHeight: 24px
    letterSpacing: 0px
  label-md:
    fontFamily: "Instrument Sans"
    fontSize: 14px
    fontWeight: 500
    lineHeight: 20px
    letterSpacing: 0px
  label-sm:
    fontFamily: "Instrument Sans"
    fontSize: 12px
    fontWeight: 500
    lineHeight: 16px
    letterSpacing: 0.2px
```

## Layout & Spacing

The desktop shell uses a **persistent left sidebar (280px)** paired with a **single main content area** with generous breathing room (`32px` page padding, `24px` card padding, `16px–24px` gaps). Layouts stay simple and uncluttered: no text or controls overlaid on top of the camera feed, and no floating widgets.

```yaml
spacing:
  gutter-xs: 4px
  gutter-sm: 8px
  gutter-md: 16px
  gutter-lg: 24px
  gutter-xl: 32px
  section: 40px
  page-margin: 32px
```

## Elevation & Depth

Hierarchy relies on **tonal surface steps** (`surface` -> `surface-container-low` -> `surface-container` -> `surface-container-high`) paired with subtle, soft ambient shadows and low-contrast `outline-variant` borders where separation helps clarity. Interactive elements display clear keyboard focus rings (`ring-2 ring-primary ring-offset-2 ring-offset-surface`).

## Shapes

Generous rounded corners give Sanket a friendly, approachable feel: `12px` for buttons and chips, `16px` for inner tiles and inputs, and `24px` for primary cards and the camera viewport.

```yaml
rounded:
  sm: 8px
  DEFAULT: 12px
  md: 12px
  lg: 16px
  xl: 24px
  full: 9999px
```

## Motion & Micro-interaction

Motion is gentle and purposeful: quick `150ms` state transitions on buttons and tabs, smooth `250ms` fill on the "Hold steady" progress bar, and calm `300ms` transitions for step trackers. All motion respects `prefers-reduced-motion`.

```yaml
motion:
  state-change:
    duration: 150ms
    delay: 0ms
    timingFunction: ease-out
  surface-enter:
    duration: 250ms
    delay: 0ms
    timingFunction: cubic-bezier(0.2, 0, 0, 1)
  progress-fill:
    duration: 300ms
    delay: 0ms
    timingFunction: ease-in-out
```

## Voice & Content Strategy

- **Tone of voice:** Warm, plain-spoken, second-person, and encouraging ("I can see your hand", "Hold your hand steady and try again"). Never blame the user.
- **Forbidden jargon:** Never use technical terms such as *model*, *landmarks*, *confidence*, *classifier*, *FPS*, or *accuracy score*. Use friendly certainty words instead: *"very sure"*, *"fairly sure"*, *"not sure"*.
- **State clarity:** Never rely on color alone—every status pairs a clear icon with plain-language words.
- **Capitalisation:** Sentence case for headings, buttons, and labels; uppercase only for recognized/spelled ASL letters and words (e.g., `HELLO`, `TARUN`, `S-A-N-K-E-T`).

## Components

Component implementations live as individual HTML sticker sheet files in
`components/`. Each file contains the canonical, styled HTML components with
`<!-- COMPONENT: name -->` comment markers. Read each file before use.

- **Alert** → `@components/alert.html` — `alert-info`
- **Button** → `@components/button.html` — `button-primary`, `button-icon`, `button-with-icon`
- **Card** → `@components/card.html` — `card-elevated`, `card-action`, `card-interactive`, `card-interactive-2`
- **Chip** → `@components/chip.html` — `chip-action`, `chip-input`, `chip-with-icon`
- **Tabs** → `@components/tabs.html` — `tabs-horizontal`, `tabs-with-icon`
