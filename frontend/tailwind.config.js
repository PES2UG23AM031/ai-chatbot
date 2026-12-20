/** @type {import('tailwindcss').Config} */
export default {
  darkMode: 'class',
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        ink: '#172026',
        mint: '#0f766e',
        coral: '#c2410c',
        paper: '#f8fafc',
      },
    },
  },
  plugins: [],
};
