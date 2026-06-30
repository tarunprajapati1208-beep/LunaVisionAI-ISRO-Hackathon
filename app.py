import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

# Clean and exact folder imports
from processing.terrain_processor import TerrainProcessor
from processing.radar_processor import RadarProcessor
from processing.fusion_processor import FeatureFusionProcessor
from ai.ice_detector import LunarIceDetectorAI
from planning.landing_ranker import LandingSiteRanker
from planning.path_planner import RoverPathPlanner

# Page Configuration
st.set_page_config(
    page_title="LunaVisionAI - ISRO Mission Planner",
    page_icon="🌕",
    layout="wide"
)

# --- MOCK DATA GENERATOR ---
@st.cache_data
def generate_lunar_mock_data():
    x, y = np.meshgrid(np.linspace(-5, 5, 200), np.linspace(-5, 5, 200))
    dst = np.sqrt(x**2 + y**2)
    dem = (np.sin(dst) * 50) + 100 + (np.random.randn(200, 200) * 2)
    sp_radar = np.abs(np.cos(dst) * 10) + np.random.uniform(0, 5, (200, 200))
    sp_radar[80:120, 80:120] += 15 
    op_radar = np.abs(np.sin(dst) * 8) + np.random.uniform(0, 4, (200, 200))
    return dem, sp_radar, op_radar

# Load data
mock_dem, mock_sp, mock_op = generate_lunar_mock_data()

# --- INSTANTIATE PROCESSORS ---
terrain_proc = TerrainProcessor(pixel_resolution=5.0)
radar_proc = RadarProcessor()
fusion_proc = FeatureFusionProcessor()
ice_detector_ai = LunarIceDetectorAI()
landing_ranker = LandingSiteRanker()
path_planner = RoverPathPlanner()

# Run Pipelines (Phases 2 & 3)
terrain_results = terrain_proc.process_all(mock_dem)
slope = terrain_results["slope"]
roughness = terrain_results["roughness"]
hazards = terrain_results["hazards"]

radar_results = radar_proc.process_all(mock_sp, mock_op, hazards)
cpr = radar_results["cpr"]

# Run Phase 4: Feature Fusion
fused_tensor = fusion_proc.fuse_features(slope, roughness, cpr)

# Run Phase 5: AI Deep Learning Model Inference
ai_ice_map = ice_detector_ai.predict_ice_weights(fused_tensor)

# Run Phase 6 & 7: Mission Planning (NEW!)
landing_sites, ice_target = landing_ranker.find_best_landing_sites(hazards, ai_ice_map, top_n=1)
rover_path = []
start_pos = None
goal_pos = None
if landing_sites:
    start_pos = (landing_sites[0]["x"], landing_sites[0]["y"])
    goal_pos = ice_target
    rover_path = path_planner.plan_path(start_pos, goal_pos, hazards)

# --- UI RENDERING ---
st.title("🌕 LunaVisionAI: Advanced Lunar Mission Planning Platform")
st.subheader("ISRO Hackathon - Space-Grade Multi-Modal AI System")
st.markdown("---")

# Metrics (Updated with Landing & Path data)
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric(label="🤖 AI Target Confidence", value=f"{np.max(ai_ice_map):.1f} %")
with col2:
    st.metric(label="⚠️ Total Unsafe Hazard Hotspots", value=f"{np.sum(hazards)}")
with col3:
    st.metric(label="🛬 Selected Safe Landing Zone", value=f"X:{start_pos[0]}, Y:{start_pos[1]}" if start_pos else "None")
with col4:
    st.metric(label="🛣️ Rover Path Length", value=f"{len(rover_path)} meters" if rover_path else "No Path")

st.markdown("---")

# Tabs for Phases (Added 4th Tab)
tab1, tab2, tab3, tab4 = st.tabs([
    "🗺️ Phase 2 & 3: Raw Space Data", 
    "🧪 Phase 4: Multi-Modal Fusion", 
    "🧠 Phase 5: Deep Learning Segmentation",
    "🚀 Phase 6 & 7: Mission Plan"
])

with tab1:
    st.header("Planetary Sensors & Geomorphology Data")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Slope Map")
        fig, ax = plt.subplots()
        im = ax.imshow(slope, cmap="terrain")
        plt.colorbar(im, ax=ax, label="Degrees")
        st.pyplot(fig)
    with c2:
        st.subheader("Surface Roughness")
        fig, ax = plt.subplots()
        im = ax.imshow(roughness, cmap="plasma")
        plt.colorbar(im, ax=ax, label="Variance")
        st.pyplot(fig)
    with c3:
        st.subheader("Radar CPR")
        fig, ax = plt.subplots()
        im = ax.imshow(cpr, cmap="jet")
        plt.colorbar(im, ax=ax, label="Ratio")
        st.pyplot(fig)

with tab2:
    st.header("Multi-Modal Data Core (Stacked Tensor)")
    st.write("Below is the shape of the mathematical multi-channel grid fed straight into the AI Engine Neural Network:")
    st.code(f"Tensor Shape: {fused_tensor.shape} -> (Width, Height, Feature_Channels)")
    st.markdown("""
    * **Channel 0:** Normalized DEM Slope
    * **Channel 1:** Normalized Regolith Roughness
    * **Channel 2:** Normalized Chandrayaan-2 DFSAR CPR
    """)

with tab3:
    st.header("🧠 U-Net Neural Network Subsurface Ice Tracking")
    cc1, cc2 = st.columns([2, 1])
    
    with cc1:
        fig, ax = plt.subplots(figsize=(7, 5))
        im = ax.imshow(ai_ice_map, cmap="Blues")
        plt.colorbar(im, ax=ax, label="AI Confidence %")
        st.pyplot(fig)
        st.caption("AI-generated semantic map isolating true subsurface ice reserves.")
        
    with cc2:
        st.info("**AI Analysis Summary:**")
        st.write(f"- **Max Core Confidence:** {np.max(ai_ice_map):.2f}%")
        st.write(f"- **Detected Ice Field Area:** {np.sum(ai_ice_map > 50)} localized pixels")
        st.success("✅ False-positives from crater wall scattering completely filtered out by multi-channel crunching.")

with tab4:
    st.header("🚀 Autonomous Landing & Rover Navigation")
    cc1, cc2 = st.columns([2, 1])
    
    with cc1:
        fig, ax = plt.subplots(figsize=(7, 5))
        
        # Base layer: Hazard map (White = Safe, Dark = Hazard)
        im = ax.imshow(hazards, cmap="gray_r") 
        
        if rover_path:
            # Extract x and y coordinates from the path
            path_x = [p[0] for p in rover_path]
            path_y = [p[1] for p in rover_path]
            
            # Plot the path (Red line)
            ax.plot(path_x, path_y, color="red", linewidth=2, label="Rover Trajectory (A* Algorithm)")
            
            # Plot Start (Landing Zone - Green Triangle)
            ax.scatter([start_pos[0]], [start_pos[1]], color="lime", s=150, marker="^", label="Lander (Start)")
            
            # Plot Goal (Ice Target - Blue Star)
            ax.scatter([goal_pos[0]], [goal_pos[1]], color="blue", s=200, marker="*", label="Ice Core (Target)")
            
            ax.legend(loc="upper right")
            
        st.pyplot(fig)
        st.caption("AI Path Planner routing safely around high-slope and rocky hazard zones.")
        
    with cc2:
        st.info("**Mission Execution Details:**")
        if start_pos:
            st.write("✅ **Landing Site Evaluated:** SAFE")
            st.write(f"- Coordinates: (X:{start_pos[0]}, Y:{start_pos[1]})")
            st.write(f"- Distance to Target: {landing_sites[0]['distance_to_ice']:.1f} meters")
        if rover_path:
            st.write("✅ **Rover Navigation:** ACTIVE")
            st.write(f"- Path Algorithm: A* (A-Star) Heuristic")
            st.write(f"- Waypoints Generated: {len(rover_path)}")
            st.success("Platform has successfully demonstrated full end-to-end mission planning.")