import { Activity } from 'lucide-react';
import '../auth/login.css';

export default function BrandingPanel() {
  return (
    <section className="roadintel-branding-panel" aria-label="RoadIntel introduction">
      <div className="roadintel-branding-image" />
      <video
        className="roadintel-branding-video"
        autoPlay
        loop
        muted
        playsInline
        controls={false}
      >
        <source src="/satellite-login.mp4" type="video/mp4" />
      </video>
      <div className="roadintel-branding-overlay" />

      <div className="roadintel-branding-content">
        <div className="roadintel-branding-mark"><Activity size={18} /><span>ROADINTEL</span></div>
        <div className="roadintel-branding-copy">
          <span className="roadintel-eyebrow">GEOSPATIAL INTELLIGENCE / 01</span>
          <h1>See the roads<br /><em>between the pixels.</em></h1>
        </div>
        <p className="roadintel-tagline">AI-extracted road networks from satellite imagery.</p>
      </div>
    </section>
  );
}
