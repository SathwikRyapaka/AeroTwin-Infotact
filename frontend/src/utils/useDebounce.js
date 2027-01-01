import { useEffect, useState } from 'react';

/**
 * Debounce rapidly changing slider values to avoid redundant API calls.
 */
export function useDebounce(value, delayMs = 160) {
  const [debounced, setDebounced] = useState(value);

  useEffect(() => {
    const timer = setTimeout(() => setDebounced(value), delayMs);
    return () => clearTimeout(timer);
  }, [value, delayMs]);

  return debounced;
}
