export function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  attrs: Readonly<Record<string, string | boolean>> = {},
  ...children: (Node | string)[]
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === true) node.setAttribute(key, '');
    else if (value !== false) node.setAttribute(key, value);
  }
  node.append(...children);
  return node;
}

const MAX_LOG_LINES = 300;

export function log(message: string, level: 'info' | 'error' = 'info'): void {
  (level === 'error' ? console.error : console.log)(message);
  const root = document.getElementById('log');
  if (!root) return;
  const line = document.createElement('div');
  line.className = level;
  line.textContent = `${new Date().toLocaleTimeString()}  ${message}`;
  root.append(line);
  while (root.childElementCount > MAX_LOG_LINES) root.firstElementChild?.remove();
  root.scrollTop = root.scrollHeight;
}
