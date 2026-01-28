"""Build Page - Template and scenario configuration."""

from __future__ import annotations

import sys
from pathlib import Path

# Add src and app to path for imports
_project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(_project_root / "src"))
sys.path.insert(0, str(_project_root))

import streamlit as st

from app.components.template_editor import (
    analysis_tab,
    finetuning_tab,
    model_tab,
    persona_tab,
    prompt_tab,
    reranking_tab,
    synthesis_tab,
    template_name_description,
    template_selector,
    tools_tab,
)
from app.services.database import (
    create_template,
    delete_template,
    duplicate_template,
    get_template,
    list_templates,
    update_template,
)
from app.utils.session import SessionManager
from research_agents.db.models import AgentTemplateCreate, AgentTemplateUpdate

st.set_page_config(
    page_title="Build - Research Agents",
    page_icon="🔧",
    layout="wide",
)

st.title("🔧 Build Template")
st.markdown("Configure your research agent using the 10-axis GAQF framework.")

# Load templates
templates = list_templates(active_only=True)

# Template selector row
col1, col2, col3, col4 = st.columns([3, 1, 1, 1])

with col1:
    selected_id = template_selector(templates)

with col2:
    duplicate_btn = st.button("📋 Duplicate", disabled=selected_id is None)

with col3:
    delete_btn = st.button("🗑️ Delete", disabled=selected_id is None, type="secondary")

with col4:
    # Spacer or additional action
    pass

# Handle duplicate action
if duplicate_btn and selected_id:
    new_name = st.session_state.get("duplicate_name", "")
    if not new_name:
        st.session_state["show_duplicate_dialog"] = True

if st.session_state.get("show_duplicate_dialog"):
    with st.form("duplicate_form"):
        st.markdown("**Duplicate Template**")
        new_name = st.text_input("New template name")
        submitted = st.form_submit_button("Create Duplicate")
        if submitted and new_name:
            try:
                new_template = duplicate_template(selected_id, new_name)
                if new_template:
                    st.success(f"Created duplicate: {new_name}")
                    st.session_state["show_duplicate_dialog"] = False
                    SessionManager.set_selected_template_id(new_template.id)
                    st.rerun()
                else:
                    st.error("Failed to duplicate template")
            except Exception as e:
                st.error(f"Error: {e}")

# Handle delete action
if delete_btn and selected_id:
    st.session_state["confirm_delete"] = True

if st.session_state.get("confirm_delete"):
    st.warning("⚠️ Are you sure you want to delete this template?")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Yes, Delete", type="primary"):
            try:
                delete_template(selected_id)
                st.success("Template deleted")
                st.session_state["confirm_delete"] = False
                SessionManager.set_selected_template_id(None)
                st.rerun()
            except Exception as e:
                st.error(f"Error: {e}")
    with col2:
        if st.button("Cancel"):
            st.session_state["confirm_delete"] = False
            st.rerun()

# Load selected template
template = get_template(selected_id) if selected_id else None

st.divider()

# Template name and description
name_desc = template_name_description(template)

# Tab-based editor for 10 axes
tab_p, tab_c, tab_t, tab_m, tab_e, tab_s, tab_r, tab_a, tab_f = st.tabs([
    "📝 Prompt (P)",
    "👤 Persona (C)",
    "🔧 Tools (T)",
    "🤖 Model (M)",
    "📊 Embed (E)",
    "🔗 Synth (S)",
    "🔄 Rerank (R)",
    "🧠 Analysis (A)",
    "🎓 Finetune (F)",
])

with tab_p:
    prompt_config = prompt_tab(template)

with tab_c:
    persona_config = persona_tab(template)

with tab_t:
    tools_config = tools_tab(template)

with tab_m:
    # Model tab handles both LLM and embedding selection
    model_config = model_tab(template)

with tab_e:
    # Embedding config is part of model_tab, show info here
    st.markdown("### 📊 Embedding Configuration")
    st.info("Embedding model is configured in the **Model (M)** tab.")
    st.markdown("**Available embedding models:**")
    st.markdown("- `openai/text-embedding-3-small` - Good quality, fast, affordable")
    st.markdown("- `openai/text-embedding-3-large` - Best quality, higher cost")
    st.markdown("- `sentence-transformers/all-MiniLM-L6-v2` - Local, free, good for development")

with tab_s:
    synthesis_config = synthesis_tab(template)

with tab_r:
    reranking_config = reranking_tab(template)

with tab_a:
    analysis_config = analysis_tab(template)

with tab_f:
    finetuning_config = finetuning_tab(template)

st.divider()

# Action buttons
col1, col2, col3 = st.columns([1, 1, 1])

with col1:
    save_btn = st.button("💾 Save Template", type="primary", use_container_width=True)

with col2:
    test_btn = st.button("🧪 Test Run", use_container_width=True, disabled=not selected_id)

with col3:
    run_btn = st.button("▶️ Run Query", use_container_width=True, disabled=not selected_id)

# Handle save
if save_btn:
    # Validate required fields
    if not name_desc.get("name"):
        st.error("Template name is required")
    elif not prompt_config.get("instruction_prompt"):
        st.error("Instruction prompt is required")
    else:
        try:
            # Merge all config
            all_config = {
                **name_desc,
                **prompt_config,
                **persona_config,
                **tools_config,
                **model_config,
                **synthesis_config,
                **reranking_config,
                **analysis_config,
                **finetuning_config,
            }

            if selected_id:
                # Update existing
                update_data = AgentTemplateUpdate(**all_config)
                result = update_template(selected_id, update_data)
                if result:
                    st.success(f"✅ Template '{result.name}' updated (v{result.version})")
                else:
                    st.error("Failed to update template")
            else:
                # Create new
                create_data = AgentTemplateCreate(**all_config)
                result = create_template(create_data)
                st.success(f"✅ Template '{result.name}' created")
                SessionManager.set_selected_template_id(result.id)
                st.rerun()

        except Exception as e:
            st.error(f"Error saving template: {e}")

# Handle test run
if test_btn and selected_id:
    SessionManager.set_selected_template_id(selected_id)
    st.session_state["run_test_mode"] = True
    st.switch_page("pages/2_run.py")

# Handle run query
if run_btn and selected_id:
    SessionManager.set_selected_template_id(selected_id)
    st.session_state["run_test_mode"] = False
    st.switch_page("pages/2_run.py")

# Show current configuration summary
if template:
    with st.expander("📊 Current Configuration Summary", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Template Info:**")
            st.markdown(f"- **ID:** `{template.id}`")
            st.markdown(f"- **Version:** {template.version}")
            st.markdown(f"- **Created:** {template.created_at.strftime('%Y-%m-%d %H:%M')}")
            st.markdown(f"- **Updated:** {template.updated_at.strftime('%Y-%m-%d %H:%M')}")

        with col2:
            st.markdown("**Configuration:**")
            st.markdown(f"- **Provider:** {template.llm_provider}")
            st.markdown(f"- **Model:** {template.llm_model}")
            st.markdown(f"- **Tools:** {len(template.enabled_tools)}")
            st.markdown(f"- **Context Mode:** {template.cross_run_context}")
