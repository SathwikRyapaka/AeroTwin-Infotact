import { useEffect, useState } from 'react';
import { Flame } from 'lucide-react';

export default function Preloader({ onComplete }) {
  const [progress, setProgress] = useState(0);
  const [isLeaving, setIsLeaving] = useState(false);

  useEffect(() => {
    let current = 0;
    const timer = setInterval(() => {
      current += Math.random() * 18 + 8;
      if (current >= 100) {
        current = 100;
        setProgress(100);
        clearInterval(timer);
        setTimeout(() => setIsLeaving(true), 220);
        setTimeout(() => onComplete?.(), 720);
      } else {
        setProgress(Math.round(current));
      }
    }, 65);

    return () => clearInterval(timer);
  }, [onComplete]);

  return (
    <div className={`preloader-overlay ${isLeaving ? 'preloader-leave' : ''}`}>
      <div className="preloader-core">
        <div className="preloader-ring">
          <Flame size={26} />
        </div>
        <div className="preloader-brand">AEROTWIN</div>
        <div className="preloader-sub">INITIALIZING WINDROSE 3D PINN ENGINE</div>
        <div className="preloader-bar-track">
          <div className="preloader-bar-fill" style={{ width: `${progress}%` }} />
        </div>
        <div className="preloader-pct">{progress}%</div>
      </div>
    </div>
  );
}
