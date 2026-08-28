import { useEffect, useRef } from 'react';
import { useNavigate } from 'react-router-dom';
import './intro.css';

export default function IntroSequence() {
  const navigate = useNavigate();
  const videoRef = useRef<HTMLVideoElement>(null);
  const hasFinished = useRef(false);

  const continueToDashboard = () => {
    if (hasFinished.current) return;
    hasFinished.current = true;
    const video = videoRef.current;
    if (video) {
      video.pause();
      video.currentTime = 0;
      video.removeAttribute('src');
      video.load();
    }
    navigate('/overview', { replace: true });
  };

  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;
    video.currentTime = 0;
    return () => {
      video.pause();
      video.removeAttribute('src');
      video.load();
    };
  }, []);

  return (
    <main className="roadintel-video-intro" aria-label="RoadIntel introduction">
      <video ref={videoRef} className="roadintel-intro-video" src="/roadintel-intro.mp4" autoPlay playsInline preload="auto" onEnded={continueToDashboard} aria-label="RoadIntel geospatial introduction" />
      <div className="roadintel-video-shade" aria-hidden="true" />
      <button className="roadintel-video-skip" type="button" onClick={continueToDashboard}>Skip Intro <span>↗</span></button>
    </main>
  );
}
