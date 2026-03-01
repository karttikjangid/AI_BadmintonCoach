import { useCallback, useState } from "react";

export function useCamera(videoRef, streamCallRef) {
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraError, setCameraError] = useState("");

  const startCamera = useCallback(async () => {
    setCameraError("");
    try {
      // When a Stream call is live, mirror the track Stream already acquired.
      if (streamCallRef.current) {
        const ms = streamCallRef.current.camera.state.mediaStream;
        if (ms && videoRef.current) {
          videoRef.current.srcObject = ms;
          await videoRef.current.play().catch(() => {});
        }
        setCameraActive(true);
        return;
      }
      // Offline fallback: raw getUserMedia for local preview only.
      if (!navigator.mediaDevices?.getUserMedia) {
        setCameraError("Camera access is not supported in this browser.");
        return;
      }
      const stream = await navigator.mediaDevices.getUserMedia({ video: true });
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play().catch(() => {});
      }
      setCameraActive(true);
    } catch (err) {
      const name = err?.name;
      if (name === "NotAllowedError" || name === "PermissionDeniedError") {
        setCameraError("Camera permission denied. Please allow access and try again.");
      } else if (name === "NotFoundError" || name === "DevicesNotFoundError") {
        setCameraError("No camera device found.");
      } else {
        setCameraError("Unable to start camera. Please try again.");
      }
      setCameraActive(false);
    }
  }, [videoRef, streamCallRef]);

  const stopCamera = useCallback(() => {
    if (videoRef.current?.srcObject) {
      for (const t of videoRef.current.srcObject.getTracks()) t.stop();
      videoRef.current.srcObject = null;
    }
    setCameraActive(false);
  }, [videoRef]);

  return { cameraActive, setCameraActive, cameraError, startCamera, stopCamera };
}
