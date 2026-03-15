/**
 * Tests for useStreamSession hook — verifies state transitions,
 * coaching event handling, and pose keypoint updates.
 *
 * Mocks @stream-io/video-react-sdk and the token API so no real
 * Stream credentials or network access are required.
 */

import { renderHook, act, waitFor } from "@testing-library/react";
import { vi, describe, it, expect, beforeEach } from "vitest";
import { useStreamSession } from "../useStreamSession.js";

// ---------------------------------------------------------------------------
// Mock shared state — each test can inspect these
// ---------------------------------------------------------------------------

let mockCallHandlers = {};

const mockCall = {
  on: vi.fn((event, handler) => {
    mockCallHandlers[event] = handler;
  }),
  join: vi.fn(() => Promise.resolve()),
  leave: vi.fn(() => Promise.resolve()),
  camera: {
    enable: vi.fn(() => Promise.resolve()),
    disable: vi.fn(() => Promise.resolve()),
    state: { mediaStream: null },
  },
};

const mockClient = {
  connectUser: vi.fn(() => Promise.resolve()),
  disconnectUser: vi.fn(() => Promise.resolve()),
  call: vi.fn(() => mockCall),
};

// Mock the Stream Video SDK
vi.mock("@stream-io/video-react-sdk", () => ({
  StreamVideoClient: vi.fn(() => mockClient),
}));

// Mock the token API
vi.mock("../../services/api.js", () => ({
  fetchStreamToken: vi.fn(() =>
    Promise.resolve({
      api_key: "test_api_key",
      user_id: "player-1",
      token: "test.jwt.token",
      call_type: "default",
      call_id: "badminton-demo-1",
    })
  ),
}));

// ---------------------------------------------------------------------------
// Test helpers
// ---------------------------------------------------------------------------

function makeVideoRef() {
  return { current: null };
}

function simulateCustomEvent(data) {
  if (mockCallHandlers["custom"]) {
    act(() => {
      mockCallHandlers["custom"]({ custom: data });
    });
  }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

describe("useStreamSession", () => {
  beforeEach(() => {
    mockCallHandlers = {};
    vi.clearAllMocks();
    // Restore mock implementations cleared by clearAllMocks
    mockCall.on.mockImplementation((event, handler) => {
      mockCallHandlers[event] = handler;
    });
    mockCall.join.mockResolvedValue(undefined);
    mockCall.camera.enable.mockResolvedValue(undefined);
    mockClient.connectUser.mockResolvedValue(undefined);
    mockClient.call.mockReturnValue(mockCall);
  });

  it("starts in idle state", () => {
    const { result } = renderHook(() => useStreamSession(makeVideoRef()));
    expect(result.current.sessionState).toBe("idle");
    expect(result.current.coachingEvents).toHaveLength(0);
    expect(result.current.poseKeypoints).toBeNull();
  });

  it("transitions idle → connecting → live on startSession", async () => {
    const { result } = renderHook(() => useStreamSession(makeVideoRef()));

    await act(async () => {
      await result.current.startSession();
    });

    expect(result.current.sessionState).toBe("live");
  });

  it("sets sessionState to error when token fetch fails", async () => {
    const { fetchStreamToken } = await import("../../services/api.js");
    fetchStreamToken.mockRejectedValueOnce(new Error("Token server 404"));

    const { result } = renderHook(() => useStreamSession(makeVideoRef()));

    await act(async () => {
      await result.current.startSession();
    });

    expect(result.current.sessionState).toBe("error");
    expect(result.current.sessionError).toContain("Token server 404");
  });

  it("adds coaching event to coachingEvents on badminton_coaching custom event", async () => {
    const { result } = renderHook(() => useStreamSession(makeVideoRef()));

    await act(async () => {
      await result.current.startSession();
    });

    simulateCustomEvent({
      type: "badminton_coaching",
      shot_type: "SMASH",
      confidence: 0.88,
      flags: ["weak_wrist_snap"],
      follow_through_ok: true,
    });

    expect(result.current.coachingEvents).toHaveLength(1);
    expect(result.current.coachingEvents[0].shot_type).toBe("SMASH");
    expect(result.current.coachingEvents[0].confidence).toBe(0.88);
    expect(result.current.coachingEvents[0].flags).toContain("weak_wrist_snap");
    expect(result.current.coachingEvents[0]).toHaveProperty("ts");
  });

  it("caps coaching events at 10 most recent", async () => {
    const { result } = renderHook(() => useStreamSession(makeVideoRef()));

    await act(async () => {
      await result.current.startSession();
    });

    for (let i = 0; i < 12; i++) {
      simulateCustomEvent({
        type: "badminton_coaching",
        shot_type: "SMASH",
        confidence: 0.8,
        flags: [],
        follow_through_ok: true,
      });
    }

    expect(result.current.coachingEvents.length).toBeLessThanOrEqual(10);
  });

  it("sets poseKeypoints on pose_update custom event", async () => {
    const { result } = renderHook(() => useStreamSession(makeVideoRef()));

    await act(async () => {
      await result.current.startSession();
    });

    simulateCustomEvent({
      type: "pose_update",
      keypoints: {
        right_shoulder: [0.5, 0.3],
        right_elbow: [0.55, 0.45],
        right_wrist: [0.6, 0.6],
      },
    });

    expect(result.current.poseKeypoints).not.toBeNull();
    expect(result.current.poseKeypoints.right_shoulder).toEqual([0.5, 0.3]);
    expect(result.current.poseKeypoints.right_elbow).toEqual([0.55, 0.45]);
  });

  it("sets coachProcessing=true on coach_status processing event", async () => {
    const { result } = renderHook(() => useStreamSession(makeVideoRef()));

    await act(async () => {
      await result.current.startSession();
    });

    simulateCustomEvent({ type: "coach_status", status: "processing" });

    expect(result.current.coachProcessing).toBe(true);
  });

  it("clears state on stopSession", async () => {
    const { result } = renderHook(() => useStreamSession(makeVideoRef()));

    await act(async () => {
      await result.current.startSession();
    });

    simulateCustomEvent({
      type: "badminton_coaching",
      shot_type: "CONTROLLED",
      confidence: 0.7,
      flags: [],
      follow_through_ok: false,
    });

    await act(async () => {
      await result.current.stopSession();
    });

    expect(result.current.sessionState).toBe("idle");
    expect(result.current.poseKeypoints).toBeNull();
    expect(result.current.participants).toHaveLength(0);
  });

  it("clears events and keypoints on new startSession", async () => {
    const { result } = renderHook(() => useStreamSession(makeVideoRef()));

    await act(async () => {
      await result.current.startSession();
    });

    simulateCustomEvent({
      type: "pose_update",
      keypoints: { right_shoulder: [0.5, 0.3] },
    });

    await act(async () => {
      await result.current.stopSession();
    });

    await act(async () => {
      await result.current.startSession();
    });

    expect(result.current.poseKeypoints).toBeNull();
    expect(result.current.coachingEvents).toHaveLength(0);
  });

  it("ignores unknown custom event types", async () => {
    const { result } = renderHook(() => useStreamSession(makeVideoRef()));

    await act(async () => {
      await result.current.startSession();
    });

    simulateCustomEvent({ type: "unknown_type", data: "ignored" });

    expect(result.current.coachingEvents).toHaveLength(0);
    expect(result.current.poseKeypoints).toBeNull();
    expect(result.current.coachProcessing).toBe(false);
  });
});
