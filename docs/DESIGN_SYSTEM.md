# Solar Intelligence Command Center design system

The industrial palette is defined in `frontend/src/index.css`: canvas `#080D12`, secondary `#101820`, cards `#15202B`, amber `#FFB020`, green `#22C55E`, red `#EF4444`, blue `#38BDF8`, primary text `#F5F7FA`, secondary text `#94A3B8`, and borders `#263544`. Inter with system fallback carries body copy; monospaced equation blocks and tabular metrics carry analysis. Amber marks active controls and model emphasis; text labels accompany every color-coded status.

The shell uses a 260 px desktop sidebar that collapses to 76 px, and a drawer below 760 px. Content uses a maximum 1730 px width, responsive KPI grids, two-column analytical layouts, scrollable tables and charts with labeled axes. Cards use restrained borders, 14 px radii, and subtle shadow. Buttons, form fields, focus rings, loading skeletons, errors, empty states and expandable provenance have shared styles. Framer Motion provides a short route entrance; `prefers-reduced-motion` disables optional motion.

Charts use Recharts with unsmoothed measured lines, `connectNulls=false`, labeled native units, tooltips, accessible figure descriptions, and separate data-context notes. Signal bars are not partition slices because signal populations overlap. Regression sweeps are labeled model-generated. Financial bars appear only when explicit conversion makes kWh available.

Accessibility work includes semantic headings, labeled controls, visible focus, text status indicators, keyboard navigation, touch-sized primary controls, and numeric inputs alongside draggable educational points. WCAG certification has not been performed.
