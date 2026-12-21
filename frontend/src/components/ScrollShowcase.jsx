import { useEffect, useRef, useState } from 'react';
import gsap from 'gsap';
import { ScrollTrigger } from 'gsap/ScrollTrigger';
import Lenis from 'lenis';
import {
  ArrowRight,
  ChevronDown,
  Sparkles,
  Activity,
  Cpu,
  Layers,
} from 'lucide-react';
import Viewport3D from './Viewport3D';

gsap.registerPlugin(ScrollTrigger);

const CHAPTERS = [
  {
    id: '01',
    eyebrow: 'AEROTWIN SERIES 01 • GEOMETRY',
    titleLead: 'PATTERNS OF',
    titleAccent: 'Airflow',
    body: 'Every turbine blade vertex is streamed from our FastAPI geometry router or synthesized procedurally with exact spanwise twist, taper, and NACA camber.',
    icon: Layers,
    preset: 'iso',
    meshMode: 'solid',
  },
  {
    id: '02',
    eyebrow: 'AEROTWIN SERIES 02 • HEAT PDE',
    titleLead: 'PHYSICS OF',
    titleAccent: 'Thermal Stress',
    body: 'Instead of black-box interpolation, AeroTwin embeds ∂T/∂t = α∇²T directly into the neural loss—predicting heat propagation across the 3D blade.',
    icon: Sparkles,
    preset: 'leading_edge',
    meshMode: 'hybrid',
  },
  {
    id: '03',
    eyebrow: 'AEROTWIN SERIES 03 • SURFACE PROBE',
    titleLead: 'TOPOLOGY &',
    titleAccent: 'Inspection',
    body: 'Scrub through time and inspect vertex-level thermal gradients, wireframe topology, and barycentric (x, y, z, T) surface probes without costly CFD remeshing.',
    icon: Activity,
    preset: 'trailing_edge',
    meshMode: 'wireframe',
  },
  {
    id: '04',
    eyebrow: 'AEROTWIN SERIES 04 • DEPLOYMENT',
    titleLead: '20,500x FASTER',
    titleAccent: 'Than CFD',
    body: 'Built for real-time aerospace engineering. Launch the interactive 3D Digital Twin Studio to control boundary conditions, colormaps, and benchmarks.',
    icon: Cpu,
    preset: 'iso',
    meshMode: 'hybrid',
  },
];

const MODULE_GALLERY = [
  {
    tag: '01 • SciML Engine',
    title: 'PyTorch & DeepXDE PINN',
    desc: 'Forward and inverse PDE solver using Xavier initialization, Tanh/Sinusoidal activations, and automatic differentiation.',
  },
  {
    tag: '02 • Physics Loss',
    title: 'Conservation Constraints',
    desc: 'Penalizes predictions for violating transient heat conduction and boundary conditions across 30,000+ collocation points.',
  },
  {
    tag: '03 • Geometry Router',
    title: 'FastAPI /blade/mesh API',
    desc: 'Streams 5,500+ parametric 3D blade vertices and triangle indices in ~139 ms with automatic procedural fallback.',
  },
  {
    tag: '04 • 3D Visualization',
    title: 'WebGL Thermal Shaders',
    desc: 'Custom GLSL fragment shaders with Inferno, Viridis, Coolwarm colormaps and interactive (x, y, z, T) surface probing.',
  },
];

export default function ScrollShowcase({
  controlsRef,
  inletTemp,
  conductivity,
  twistDegrees,
  tipTaper,
  colormap,
  meshInfo,
  hoverProbe,
  pinnedProbe,
  onProbeHover,
  onProbePin,
  onClearPin,
  onMeshLoaded,
  onEnterStudio,
  onOpenBenchmarks,
  onScrollStateChange,
}) {
  const scrollRef = useRef(null);
  const flowRef = useRef(null);
  const [scrollProgress, setScrollProgress] = useState(0);
  const [activeIndex, setActiveIndex] = useState(0);
  const [presetVersion, setPresetVersion] = useState(0);

  useEffect(() => {
    const wrapper = scrollRef.current;
    const content = flowRef.current;
    if (!wrapper || !content) return undefined;

    const prefersReducedMotion = window.matchMedia(
      '(prefers-reduced-motion: reduce)'
    ).matches;

    let lenis = null;
    let rafId = null;

    if (!prefersReducedMotion) {
      lenis = new Lenis({
        wrapper,
        content,
        duration: 1.15,
        smoothWheel: true,
      });

      lenis.on('scroll', ScrollTrigger.update);
      const raf = (timeMs) => {
        lenis.raf(timeMs);
        rafId = requestAnimationFrame(raf);
      };
      rafId = requestAnimationFrame(raf);
    }

    const handleScroll = () => {
      const maxScroll = Math.max(1, wrapper.scrollHeight - wrapper.clientHeight);
      const ratio = Math.max(0, Math.min(1, wrapper.scrollTop / maxScroll));
      setScrollProgress(ratio);
      onScrollStateChange?.(wrapper.scrollTop > 32);

      const nextIdx = Math.min(
        CHAPTERS.length - 1,
        Math.floor(ratio * CHAPTERS.length * 1.15)
      );
      setActiveIndex((prev) => {
        if (prev !== nextIdx) setPresetVersion((v) => v + 1);
        return nextIdx;
      });
    };

    wrapper.addEventListener('scroll', handleScroll, { passive: true });

    const ctx = gsap.context(() => {
      if (prefersReducedMotion) return;

      gsap.from('.hero-stagger', {
        y: 28,
        opacity: 0,
        duration: 0.85,
        stagger: 0.12,
        ease: 'power3.out',
      });

      gsap.utils.toArray('.chapter-card').forEach((card) => {
        gsap.from(card, {
          y: 36,
          opacity: 0,
          duration: 0.75,
          ease: 'power3.out',
          scrollTrigger: {
            trigger: card,
            scroller: wrapper,
            start: 'top 82%',
            toggleActions: 'play none none reverse',
          },
        });
      });

      gsap.utils.toArray('[data-count-target]').forEach((el) => {
        const target = parseFloat(el.getAttribute('data-count-target') || '0');
        const suffix = el.getAttribute('data-count-suffix') || '';
        const decimals = parseInt(el.getAttribute('data-count-decimals') || '0', 10);
        const obj = { val: 0 };

        gsap.to(obj, {
          val: target,
          duration: 1.5,
          ease: 'power2.out',
          scrollTrigger: {
            trigger: el,
            scroller: wrapper,
            start: 'top 88%',
            once: true,
          },
          onUpdate: () => {
            el.textContent =
              (decimals > 0 ? obj.val.toFixed(decimals) : Math.round(obj.val).toLocaleString()) +
              suffix;
          },
        });
      });
    }, flowRef);

    return () => {
      wrapper.removeEventListener('scroll', handleScroll);
      ctx.revert();
      if (rafId) cancelAnimationFrame(rafId);
      if (lenis) lenis.destroy();
      onScrollStateChange?.(false);
    };
  }, [onScrollStateChange]);

  const currentChapter = CHAPTERS[activeIndex];
  const scrubbedTime = +(scrollProgress * 10).toFixed(2);

  const scrollToSection = (idx) => {
    const wrapper = scrollRef.current;
    if (!wrapper) return;
    const sections = wrapper.querySelectorAll('.chapter-section');
    if (sections[idx]) {
      sections[idx].scrollIntoView({ behavior: 'smooth', block: 'center' });
    }
  };

  return (
    <div className="showcase-wrapper" ref={scrollRef}>
      <div className="showcase-sticky-stage">
        <Viewport3D
          controlsRef={controlsRef}
          cameraPreset={currentChapter.preset}
          cameraPresetVersion={presetVersion}
          onSelectPreset={() => setPresetVersion((v) => v + 1)}
          time={scrubbedTime}
          inletTemp={inletTemp}
          conductivity={conductivity}
          twistDegrees={twistDegrees}
          tipTaper={tipTaper}
          colormap={colormap}
          meshMode={currentChapter.meshMode}
          materialMode="shader"
          showAxes={false}
          autoRotate
          isPlaying
          meshInfo={meshInfo}
          hoverProbe={hoverProbe}
          pinnedProbe={pinnedProbe}
          onProbeHover={onProbeHover}
          onProbePin={onProbePin}
          onClearPin={onClearPin}
          onMeshLoaded={onMeshLoaded}
          compactHud
        />

        <div className="showcase-progress-rail">
          {CHAPTERS.map((chap, idx) => (
            <button
              key={chap.id}
              type="button"
              className={`rail-dot ${idx === activeIndex ? 'rail-dot-active' : ''}`}
              onClick={() => scrollToSection(idx)}
              title={`Chapter ${chap.id}: ${chap.titleLead} ${chap.titleAccent}`}
            >
              <span>{chap.id}</span>
            </button>
          ))}
        </div>
      </div>

      <div className="showcase-flow" ref={flowRef}>
        <section className="hero-section">
          <div className="hero-content">
            <div className="hero-eyebrow hero-stagger">
              WINDROSE SERIES • PHYSICS-INFORMED DIGITAL TWIN
            </div>
            <h1 className="hero-title hero-stagger">
              Patterns of <em>Thermal Physics</em>
            </h1>
            <p className="hero-subtitle hero-stagger">
              AeroTwin unites PyTorch Physics-Informed Neural Networks with real-time
              3D WebGL visualization—predicting heat distribution across next-generation
              turbine blades in milliseconds instead of hours of CFD.
            </p>
            <div className="hero-cta-row hero-stagger">
              <button
                type="button"
                className="btn btn-primary"
                onClick={onEnterStudio}
              >
                Explore 3D Studio
                <ArrowRight size={15} />
              </button>
              <button
                type="button"
                className="btn"
                onClick={() => scrollToSection(0)}
              >
                Begin Narrative
              </button>
            </div>
            <div className="scroll-indicator hero-stagger">
              <ChevronDown size={15} />
              <span>Scroll to scrub thermal simulation</span>
            </div>
          </div>
        </section>

        <div className="showcase-chapters">
          {CHAPTERS.map((chap, idx) => {
            const Icon = chap.icon;
            const isActive = idx === activeIndex;
            return (
              <section
                key={chap.id}
                className={`chapter-section ${isActive ? 'chapter-active' : ''}`}
              >
                <div className="chapter-card">
                  <div className="chapter-eyebrow">
                    <Icon size={13} />
                    <span>{chap.eyebrow}</span>
                  </div>
                  <h2 className="chapter-title">
                    {chap.titleLead}{' '}
                    <span className="chapter-title-accent">{chap.titleAccent}</span>
                  </h2>
                  <p className="chapter-body">{chap.body}</p>

                  <div className="chapter-footer">
                    <span className="chapter-telemetry">
                      t = {scrubbedTime.toFixed(2)}s • Mode: {chap.meshMode.toUpperCase()}
                    </span>
                    {idx === CHAPTERS.length - 1 ? (
                      <button
                        type="button"
                        className="btn btn-primary"
                        onClick={onEnterStudio}
                      >
                        Launch 3D Studio
                        <ArrowRight size={14} />
                      </button>
                    ) : (
                      <button
                        type="button"
                        className="btn btn-sm"
                        onClick={() => scrollToSection(idx + 1)}
                      >
                        Next Chapter
                        <ArrowRight size={12} />
                      </button>
                    )}
                  </div>
                </div>
              </section>
            );
          })}
        </div>

        <section className="stats-gallery-band">
          <div className="stats-grid">
            <div className="stat-card">
              <div
                className="stat-number"
                data-count-target="20500"
                data-count-suffix="x"
              >
                20,500x
              </div>
              <div className="stat-label">Faster Inference vs. Traditional CFD</div>
            </div>
            <div className="stat-card">
              <div
                className="stat-number"
                data-count-target="5548"
                data-count-suffix="+"
              >
                5,548+
              </div>
              <div className="stat-label">Parametric 3D Blade Vertices Streamed</div>
            </div>
            <div className="stat-card">
              <div
                className="stat-number"
                data-count-target="10.0"
                data-count-decimals="1"
                data-count-suffix=" s"
              >
                10.0 s
              </div>
              <div className="stat-label">Transient Heat Propagation Horizon</div>
            </div>
            <div className="stat-card">
              <div
                className="stat-number"
                data-count-target="12"
                data-count-suffix=" ms"
              >
                12 ms
              </div>
              <div className="stat-label">Real-Time Thermal Field Evaluation</div>
            </div>
          </div>

          <div className="gallery-header">
            <div>
              <div className="hero-eyebrow">SYSTEM ARCHITECTURE</div>
              <h2 className="gallery-title">Core AeroTwin Modules</h2>
            </div>
            <button
              type="button"
              className="btn"
              onClick={onOpenBenchmarks}
            >
              View CFD Benchmarks
              <ArrowRight size={14} />
            </button>
          </div>

          <div className="horizontal-gallery">
            {MODULE_GALLERY.map((mod) => (
              <article key={mod.tag} className="gallery-card">
                <span className="gallery-card-tag">{mod.tag}</span>
                <h3>{mod.title}</h3>
                <p>{mod.desc}</p>
              </article>
            ))}
          </div>
        </section>

        <footer className="site-footer">
          <div>
            <div className="brand-title">AeroTwin</div>
            <div className="brand-subtitle">
              Industrial Digital Twins &amp; Scientific Machine Learning (SciML)
            </div>
          </div>
          <div className="footer-links">
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => scrollRef.current?.scrollTo({ top: 0, behavior: 'smooth' })}
            >
              Back to Top
            </button>
            <button
              type="button"
              className="btn btn-sm"
              onClick={onEnterStudio}
            >
              3D Studio
            </button>
            <button
              type="button"
              className="btn btn-sm"
              onClick={onOpenBenchmarks}
            >
              CFD Benchmarks
            </button>
          </div>
        </footer>
      </div>
    </div>
  );
}
