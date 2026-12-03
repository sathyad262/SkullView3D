/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx,ts,tsx}'],
  theme: {
    extend: {
      colors: {
        medical: {
          950: '#070b12',
          900: '#0c121e',
          800: '#131d2e',
          700: '#1c2a40',
          accent: '#2dd4bf',
          cyan: '#38bdf8',
        },
      },
    },
  },
  plugins: [],
}
