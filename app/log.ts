const MAX_LINES = 300;

export function log(message: string, level: 'info' | 'error' = 'info'): void {
  (level === 'error' ? console.error : console.log)(message);
  const root = document.getElementById('log');
  if (!root) return;
  const line = document.createElement('div');
  line.className = level;
  line.textContent = `${new Date().toLocaleTimeString()}  ${message}`;
  root.append(line);
  while (root.childElementCount > MAX_LINES) root.firstElementChild?.remove();
  root.scrollTop = root.scrollHeight;
}
