from client import make_judge_functions
from hypergraph import AgentHyperGraph
from structures import AgentNode, HyperEdge


JUDGE_PERSONAS = {
    "judge_1": (
        "Source-fidelity auditor: focus on preserving meaning, logical "
        "relations, negation, facts, and completeness. Look closely for "
        "subtle omissions or additions."
    ),
    "judge_2": (
        "Fluency specialist: focus on grammatical correctness, idiomatic "
        "English, readability, and awkward or overly literal phrasing. "
        "Check whether the translation preserves the rhyme, tone and "
        "structure of the original poem."
    ),
    "judge_3": (
        "Background expert: check whether the translation is able to capture "
        "cultural and historical context that the original poem contains."
    ),
    "judge_4": (
        "Style and register critic: focus on tone, voice, formality, "
        "rhetorical effect, and culturally specific nuance. Put emphasis "
        "on whether the translation captures the original aesthetic value "
        "such as the concise expressions of classical Chinese showing "
        "poetic elegance and whether this is preserved in translation."
    ),
    "judge_5": (
        "Adversarial quality auditor: independently challenge unsupported "
        "scores, inspect all four metrics for overlooked errors, and test "
        "whether each rationale is supported by the source and draft."
    ),
}


def build_agent_graph(judge_temperature: float = 2.0) -> AgentHyperGraph:
    """Build the optimized debate graph containing judges only."""
    judge_ids = tuple(JUDGE_PERSONAS)
    nodes = []
    for judge_id, persona in JUDGE_PERSONAS.items():
        initial, expensive_debate, cheap_debate = make_judge_functions(
            persona,
            judge_id=judge_id,
            temperature=judge_temperature,
        )
        nodes.append(
            AgentNode(
                node_id=judge_id,
                description=(
                    f"{persona} Evaluate all three drafts on all four "
                    "metrics, then debate the other judges' evidence."
                ),
                expensive_model=expensive_debate,
                cheap_model=cheap_debate,
                probe_model=initial,
                expensive_cost_weight=1.0,
                cheap_cost_weight=0.15,
            )
        )

    edges = [
        HyperEdge(
            edge_id="judge_panel_debate",
            members=judge_ids,
            description=(
                "All judges exchange initial evaluations and debate "
                "evidence across every draft."
            ),
        ),
    ]

    return AgentHyperGraph(
        nodes=nodes,
        edges=edges,
        output_node_id="judge_1",
    )
