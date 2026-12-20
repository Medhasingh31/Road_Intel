import { useEffect, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import './LandingOverview.css';
import rawScene from '../assets/raw-scene.jpeg';
import classifiedRoad from '../assets/classified-road.jpeg';
import networkGraph from '../assets/network-graph.png';
import frontVideo from '../assets/front_video.mp4';

export default function LandingOverview() {
  const navigate = useNavigate();
  const [isScrolled, setIsScrolled] = useState(false);
  const containerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const handleScroll = () => {
      setIsScrolled(window.scrollY > 10);
    };
    window.addEventListener('scroll', handleScroll);
    return () => window.removeEventListener('scroll', handleScroll);
  }, []);

  useEffect(() => {
    // Scroll reveal triggers
    const revealEls = containerRef.current?.querySelectorAll('.reveal');
    if (!revealEls) return;

    const io = new IntersectionObserver(
      (entries) => {
        entries.forEach((e) => {
          if (e.isIntersecting) {
            e.target.classList.add('in');
          }
        });
      },
      { threshold: 0.15 }
    );

    revealEls.forEach((el) => io.observe(el));
    return () => {
      revealEls.forEach((el) => io.unobserve(el));
      io.disconnect();
    };
  }, []);

  useEffect(() => {
    // Count-up stats
    const counters = containerRef.current?.querySelectorAll('[data-count]');
    if (!counters) return;

    const countIO = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (!entry.isIntersecting) return;
          const el = entry.target as HTMLElement;
          const target = parseFloat(el.getAttribute('data-count') || '0');
          const suffix = el.getAttribute('data-suffix') || '';
          const isBig = target >= 1000;
          let start: number | null = null;
          const dur = 1400;

          function step(ts: number) {
            if (!start) start = ts;
            const p = Math.min((ts - start) / dur, 1);
            const eased = 1 - Math.pow(1 - p, 3);
            const val = target * eased;
            el.textContent =
              (isBig ? Math.round(val).toLocaleString() : Math.round(val)) + suffix;
            if (p < 1) requestAnimationFrame(step);
          }

          requestAnimationFrame(step);
          countIO.unobserve(el);
        });
      },
      { threshold: 0.5 }
    );

    counters.forEach((el) => countIO.observe(el));
    return () => {
      counters.forEach((el) => countIO.unobserve(el));
      countIO.disconnect();
    };
  }, []);

  const handleCreateProjectClick = (e: React.MouseEvent) => {
    e.preventDefault();
    navigate('/project/new');
  };

  const handleModuleClick = (path: string) => {
    navigate(path);
  };

  return (
    <div className="landing-overview-root" ref={containerRef}>
      {/* ---------- nav ---------- */}
      <nav id="nav" className={isScrolled ? 'scrolled' : ''}>
        <div className="wrap nav-inner">
          <div className="brand">
            <div className="brand-mark">
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none">
                <path
                  d="M2 14 L7 14 L9 7 L13 19 L16 10 L18 14 L22 14"
                  stroke="#17E97A"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            </div>
            <div className="brand-text">
              <div className="name">ROADINTEL</div>
              <div className="tag">GEOAI ENGINE</div>
            </div>
          </div>
          <div className="nav-links">
            <a href="#capabilities">Platform</a>
            <a href="#workflow">Workflow</a>
            <a href="#gallery">Extraction</a>
          </div>
          <div className="nav-cta">
            <a href="#access" className="btn btn-primary" onClick={handleCreateProjectClick}>
              Create Project →
            </a>
          </div>
        </div>
      </nav>

      {/* ---------- hero ---------- */}
      <header className="hero">
        <div className="grid-tex"></div>
        <div className="wrap hero-grid">
          <div>
            <div className="eyebrow">SATELLITE-DERIVED ROAD NETWORK EXTRACTION</div>
            <h1>
              Every satellite scene
              <br />
              hides a <em>road network.</em>
              <br />
              We pull it out.
            </h1>
            <p className="lead">
              RoadIntel classifies, vectorizes, and graphs road infrastructure directly from raw
              satellite imagery — turning a static scene into a routable, queryable network in
              seconds.
            </p>
            <div className="hero-actions">
              <a href="#access" className="btn btn-primary" onClick={handleCreateProjectClick}>
                Create Project →
              </a>
              <a href="#workflow" className="btn btn-ghost">
                See how it works
              </a>
            </div>
            <div className="hero-proof">
              <span>
                <b>117</b> nodes
              </span>
              <span className="dot-sep"></span>
              <span>
                <b>96</b> edges extracted
              </span>
              <span className="dot-sep"></span>
              <span>
                from one 1024×1024 scene in <b>4.2s</b>
              </span>
            </div>
          </div>

          <div className="scene reveal in">
            <div className="scene-canvas" id="heroCanvas">
              <div className="scanline"></div>
              <div className="hud-brackets">
                <span className="bracket-tl" />
                <span className="bracket-tr" />
                <span className="bracket-bl" />
                <span className="bracket-br" />
              </div>
              <video 
                src={frontVideo} 
                autoPlay 
                loop 
                muted 
                playsInline 
                style={{ width: "100%", height: "100%", objectFit: "cover", display: "block" }}
              />
            </div>
          </div>
        </div>
      </header>

      {/* ---------- stats strip ---------- */}
      <section className="stats">
        <div className="wrap stats-grid">
          <div className="stat-cell reveal">
            <div className="stat-label">Scenes processed</div>
            <div className="stat-value" data-count="48200">
              0
            </div>
          </div>
          <div className="stat-cell reveal">
            <div className="stat-label">Road km extracted</div>
            <div className="stat-value" data-count="212000">
              0
            </div>
          </div>
          <div className="stat-cell reveal">
            <div className="stat-label">Extraction accuracy</div>
            <div className="stat-value">
              <span data-count="97" data-suffix="%">
                0%
              </span>
            </div>
          </div>
          <div className="stat-cell reveal">
            <div className="stat-label">Avg. scene processing</div>
            <div className="stat-value">
              <span data-count="4" data-suffix="s">
                0s
              </span>
            </div>
          </div>
        </div>
      </section>

      {/* ---------- capabilities ---------- */}
      <section id="capabilities">
        <div className="wrap">
          <div className="section-head reveal">
            <div className="eyebrow">PLATFORM MODULES</div>
            <h2>One console, from raw tile to routable graph.</h2>
            <p>
              Five modules, each mapped to a stage of turning pixels into infrastructure intelligence
              — no separate tools, no manual digitizing.
            </p>
          </div>
          <div className="cap-grid reveal">
            <div className="cap-card" onClick={() => handleModuleClick('/analysis')}>
              <div className="cap-icon">
                <svg viewBox="0 0 24 24" fill="none" strokeWidth="1.8">
                  <rect x="3" y="4" width="18" height="16" rx="2" />
                  <path d="M3 9h18" />
                </svg>
              </div>
              <h3>Analysis Workspace</h3>
              <p>
                Load, tile, and inspect satellite imagery in one workspace shared across every
                downstream module.
              </p>
              <span className="cap-tag">Module 02 · Run First</span>
            </div>
            <div className="cap-card" onClick={() => handleModuleClick('/routes')}>
              <div className="cap-icon">
                <svg viewBox="0 0 24 24" fill="none" strokeWidth="1.8">
                  <circle cx="12" cy="12" r="9" />
                  <path d="M12 3v4M21 12h-4M12 21v-4M3 12h4" />
                </svg>
              </div>
              <h3>New Route Discovery</h3>
              <p>
                Drop a start and destination pin and get feasible routes scored against terrain,
                canopy, and obstacle penalties.
              </p>
              <span className="cap-tag">Module 03 · Post-Analysis</span>
            </div>
            <div className="cap-card" onClick={() => handleModuleClick('/classification')}>
              <div className="cap-icon">
                <svg viewBox="0 0 24 24" fill="none" strokeWidth="1.8">
                  <path d="M20.5 8.5l-8.5-5-8.5 5v7l8.5 5 8.5-5v-7z" />
                  <path d="M3.5 8.5l8.5 5 8.5-5" />
                </svg>
              </div>
              <h3>Road Classification</h3>
              <p>
                Segments are tiered — arterial, collector, local, minor — with surface-quality
                confidence for each.
              </p>
              <span className="cap-tag">Module 04 · Post-Analysis</span>
            </div>
            <div className="cap-card" onClick={() => handleModuleClick('/network')}>
              <div className="cap-icon">
                <svg viewBox="0 0 24 24" fill="none" strokeWidth="1.8">
                  <circle cx="5" cy="6" r="2" />
                  <circle cx="19" cy="6" r="2" />
                  <circle cx="12" cy="18" r="2" />
                  <path d="M5 8v3a3 3 0 003 3h1M19 8v3a3 3 0 01-3 3h-1" />
                </svg>
              </div>
              <h3>Network Intelligence</h3>
              <p>
                Converts extracted roads into a topological graph — nodes, edges, junctions, gamma
                index, dead ends.
              </p>
              <span className="cap-tag">Module 05 · Post-Analysis</span>
            </div>
            <div className="cap-card" onClick={() => handleModuleClick('/comparison')}>
              <div className="cap-icon">
                <svg viewBox="0 0 24 24" fill="none" strokeWidth="1.8">
                  <path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z" />
                  <path d="M12 12l8-4.5M12 12v9M12 12L4 7.5" />
                </svg>
              </div>
              <h3>Comparison Mode</h3>
              <p>
                Run two epochs of the same region side by side to surface what infrastructure
                changed, and where.
              </p>
              <span className="cap-tag">Module 06 · Post-Analysis</span>
            </div>
          </div>
        </div>
      </section>

      {/* ---------- workflow ---------- */}
      <section id="workflow">
        <div className="wrap">
          <div className="section-head reveal">
            <div className="eyebrow">THE PIPELINE</div>
            <h2>Five steps, one continuous pipeline.</h2>
            <p>
              Each stage feeds the next automatically — no re-uploading, no exporting between
              tools.
            </p>
          </div>
          <div className="flow reveal">
            <div className="flow-line"></div>
            <div className="flow-steps">
              <div className="flow-step">
                <div className="num">01</div>
                <h4>Upload scene</h4>
                <p>Add a satellite tile to the project's imagery library.</p>
              </div>
              <div className="flow-step">
                <div className="num">02</div>
                <h4>Classify roads</h4>
                <p>Segments are tiered by class and surface quality.</p>
              </div>
              <div className="flow-step">
                <div className="num">03</div>
                <h4>Discover routes</h4>
                <p>Set waypoints, get ranked feasible paths.</p>
              </div>
              <div className="flow-step">
                <div className="num">04</div>
                <h4>Analyze network</h4>
                <p>Build the graph — nodes, edges, junctions.</p>
              </div>
              <div className="flow-step">
                <div className="num">05</div>
                <h4>Compare epochs</h4>
                <p>Diff two dates of the same region over time.</p>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* ---------- gallery ---------- */}
      <section id="gallery">
        <div className="wrap">
          <div className="section-head reveal">
            <div className="eyebrow">FROM PIXELS TO GRAPH</div>
            <h2>Watch a scene get read.</h2>
            <p>The same 1024×1024 tile at three stages of the pipeline.</p>
          </div>
          <div className="gal-grid reveal">
            <div className="gal-card">
              <div className="gal-canvas">
                <img src={rawScene} alt="Raw scene satellite imagery" style={{ width: "100%", height: "100%", objectFit: "cover", display: "block" }} />
              </div>
              <div className="gal-caption">
                <span className="n">Raw scene</span>
                <span className="t">206_SAT.TIF</span>
              </div>
            </div>

            <div className="gal-card">
              <div className="gal-canvas">
                <img src={classifiedRoad} alt="Classified road network" style={{ width: "100%", height: "100%", objectFit: "cover", display: "block" }} />
              </div>
              <div className="gal-caption">
                <span className="n">Classified</span>
                <span className="t">4 TIERS</span>
              </div>
            </div>

            <div className="gal-card">
              <div className="gal-canvas">
                <img src={networkGraph} alt="Extracted road network graph" style={{ width: "100%", height: "100%", objectFit: "cover", display: "block" }} />
              </div>
              <div className="gal-caption">
                <span className="n">Network graph</span>
                <span className="t">2 JUNCTIONS</span>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* ---------- cta band ---------- */}
      <section className="cta-band" id="access">
        <div className="grid-tex"></div>
        <div className="wrap reveal">
          <div className="eyebrow" style={{ justifyContent: 'center' }}>
            READY WHEN YOU ARE
          </div>
          <h2>
            Point it at a scene.
            <br />
            Get back a network.
          </h2>
          <p>No manual digitizing, no GIS pipeline to stitch together yourself.</p>
          <div className="cta-actions">
            <a href="#" className="btn btn-primary" onClick={handleCreateProjectClick}>
              Create Project →
            </a>
            <a href="#capabilities" className="btn btn-ghost">
              Explore modules
            </a>
          </div>
        </div>
      </section>

      {/* ---------- footer ---------- */}
      <footer>
        <div className="wrap">
          <div className="foot-grid">
            <div className="brand">
              <div className="brand-mark">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none">
                  <path
                    d="M2 14 L7 14 L9 7 L13 19 L16 10 L18 14 L22 14"
                    stroke="#17E97A"
                    strokeWidth="2"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
              </div>
              <div className="brand-text">
                <div className="name">ROADINTEL</div>
                <div className="tag">GEOAI ENGINE</div>
              </div>
            </div>
            <div className="foot-cols">
              <div className="foot-col">
                <h5>Platform</h5>
                <a href="#capabilities">Modules</a>
                <a href="#workflow">Pipeline</a>
                <a href="#gallery">Extraction</a>
              </div>
              <div className="foot-col">
                <h5>Resources</h5>
                <a href="#">Changelog</a>
              </div>
              <div className="foot-col">
                <h5>Company</h5>
                <a href="#">About</a>
                <a href="#">Contact</a>
              </div>
            </div>
          </div>
          <div className="foot-bottom">
            <span>© 2026 ROADINTEL — GEOAI ENGINE</span>
            <span>
              BUILD 1.0.0 · STATUS:{' '}
              <span style={{ color: 'var(--green)' }}>OPERATIONAL</span>
            </span>
          </div>
        </div>
      </footer>
    </div>
  );
}
