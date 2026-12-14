/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        canvas: "#090B0E",
        panel: "#11151B",
        control: "#181E27",
        hairline: "#232B36",
        ink: "#E6EDF3",
        muted: "#8B949E",
        accent: "#2F81F7",
        normal: "#2EA043",
        uncertain: "#D29922",
        pneumonia: "#F85149",
      },
      fontFamily: {
        sans: ["Inter", "system-ui", "-apple-system", "sans-serif"],
        mono: ["JetBrains Mono", "Consolas", "monospace"],
      },
    },
  },
  plugins: [],
};
