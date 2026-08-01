---
tokens:
  colors:
    surface: "#0F0F14"
    surface-dim: "#1A1A24"
    surface-card: "#1E1E2E"
    surface-hover: "#252538"
    on-surface: "#E8E6F0"
    on-surface-dim: "#9896A8"
    primary: "#8B5CF6"
    primary-dim: "#6D28D9"
    on-primary: "#FFFFFF"
    accent: "#06B6D4"
    accent-dim: "#0891B2"
    error: "#F43F5E"
    success: "#10B981"
    border: "rgba(148, 163, 184, 0.12)"
    border-hover: "rgba(148, 163, 184, 0.25)"
    emotion-anger: "#EF4444"
    emotion-disgust: "#22C55E"
    emotion-fear: "#A855F7"
    emotion-happy: "#FBBF24"
    emotion-neutral: "#94A3B8"
    emotion-sad: "#3B82F6"
  typography:
    h1:
      fontFamily: "'Inter', sans-serif"
      fontSize: "clamp(1.75rem, 3vw, 2.25rem)"
      fontWeight: "700"
      letterSpacing: "-0.02em"
      lineHeight: "1.2"
    h2:
      fontFamily: "'Inter', sans-serif"
      fontSize: "clamp(1.25rem, 2vw, 1.5rem)"
      fontWeight: "600"
      letterSpacing: "-0.01em"
      lineHeight: "1.3"
    body-md:
      fontFamily: "'Inter', sans-serif"
      fontSize: "1rem"
      fontWeight: "400"
      lineHeight: "1.6"
    body-sm:
      fontFamily: "'Inter', sans-serif"
      fontSize: "0.875rem"
      fontWeight: "400"
      lineHeight: "1.5"
    mono:
      fontFamily: "'JetBrains Mono', 'Fira Code', monospace"
      fontSize: "0.875rem"
      fontWeight: "500"
      lineHeight: "1.5"
  spacing:
    xs: "4px"
    sm: "8px"
    md: "16px"
    lg: "24px"
    xl: "32px"
    xxl: "48px"
  rounded:
    sm: "6px"
    md: "12px"
    lg: "16px"
    xl: "24px"
    full: "9999px"
  effects:
    shadow-sm: "0 1px 2px rgba(0, 0, 0, 0.3)"
    shadow-md: "0 4px 12px rgba(0, 0, 0, 0.4)"
    shadow-lg: "0 8px 24px rgba(0, 0, 0, 0.5)"
    shadow-glow-primary: "0 0 20px rgba(139, 92, 246, 0.3)"
    shadow-glow-accent: "0 0 20px rgba(6, 182, 212, 0.3)"
    transition-fast: "150ms ease"
    transition-normal: "250ms ease"
    transition-slow: "400ms ease"
    gradient-primary: "linear-gradient(135deg, #8B5CF6 0%, #06B6D4 100%)"
    gradient-surface: "linear-gradient(180deg, #0F0F14 0%, #1A1A24 100%)"
  components:
    card:
      backgroundColor: "{colors.surface-card}"
      borderRadius: "{rounded.md}"
      border: "1px solid {colors.border}"
      padding: "{spacing.lg}"
    button-primary:
      background: "{effects.gradient-primary}"
      textColor: "{colors.on-primary}"
      borderRadius: "{rounded.md}"
      padding: "{spacing.sm} {spacing.lg}"
      fontWeight: "600"
    probability-bar:
      backgroundColor: "{colors.surface-dim}"
      borderRadius: "{rounded.full}"
      height: "8px"
    result-badge:
      borderRadius: "{rounded.lg}"
      padding: "{spacing.sm} {spacing.md}"
      fontFamily: "{typography.mono.fontFamily}"
      fontWeight: "700"
---

## Overview
Saggin SER — a Speech Emotion Recognition web application. Deep dark mode with subtle purple-to-cyan gradient accents. Professional, data-driven aesthetic. The design conveys analytical precision with emotional warmth through color-coded emotion indicators.

## Colors
- Surface hierarchy: 3-tier depth (surface → surface-dim → surface-card) creates visual layering without harsh borders
- Primary purple (#8B5CF6) for interactive elements and focus states
- Accent cyan (#06B6D4) for secondary actions and data highlights
- Each emotion has a dedicated semantic color that persists across all visualizations

## Typography
- Inter for all UI text — clean, legible, modern sans-serif
- JetBrains Mono for metrics, latency values, and technical readouts
- Responsive heading sizes via clamp() for mobile-to-desktop fluidity

## Layout
- Single-page layout: hero header → audio input → results panel
- Cards use surface-card background with subtle border for separation
- Generous spacing (24-48px between sections) for breathing room

## Components
- Audio input: prominent recording button with primary gradient, upload alternative
- Result card: large emotion label with emotion-specific color, confidence percentage in mono font
- Probability bars: horizontal bars with emotion-specific colors, percentage labels aligned right
- Latency readout: small mono-font chip showing DSP / inference / total times

## Do's and Don'ts
- DO use emotion-specific colors consistently across all views
- DO use the mono font for all numerical values and metrics
- DO maintain the 3-tier surface hierarchy for depth
- DON'T use pure white text — use on-surface (#E8E6F0) for primary text
- DON'T use gradients on body text
- DON'T add decorative borders — use the subtle rgba border tokens only
