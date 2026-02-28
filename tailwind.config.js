/** @type {import('tailwindcss').Config} */
module.exports = {
  darkMode: 'class',
  content: ["./templates/**/*.html"],
  theme: {
    extend: {
      colors: {
        'quantum-blue': '#0070f3',
        'quantum-cyan': '#00d4ff',
        'research-dark': '#0f172a',
        'research-darker': '#020617',
        'panel': '#1e293b',
        'panel-light': '#334155',
      },
      fontFamily: {
        mono: ['"JetBrains Mono"', 'monospace'],
      },
    },
  },
  plugins: [],
}
