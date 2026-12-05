// Vite (and so Vitest) imports a shader file's text with ?raw
declare module '*.wgsl?raw' {
  const code: string;
  export default code;
}
