import { useEffect, useRef } from "react";
import "./RoadIntelIntro.css";
function RoadIntelIntro({ onComplete }) {
  const videoRef = useRef(null);

  useEffect(() => {
    const video = videoRef.current;

    if (!video) return;

    video.volume = 0.7;

    const playVideo = async () => {
      try {
        await video.play();
      } catch (error) {
        console.log("Video autoplay blocked:", error);
      }
    };

    playVideo();

    return () => {
      video.pause();
      video.currentTime = 0;
    };
  }, []);

  const handleSkip = () => {
    if (videoRef.current) {
      videoRef.current.pause();
    }

    onComplete();
  };

  return (
    <div className="roadintel-intro">
      <video
        ref={videoRef}
        src="/roadintel-intro.mp4"
        autoPlay
        playsInline
        controls={false}
        onEnded={onComplete}
      />

      <button
        className="skip-intro"
        onClick={handleSkip}
      >
        Skip Intro
      </button>
    </div>
  );
}

export default RoadIntelIntro;