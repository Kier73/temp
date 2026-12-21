"""A hand-authored relational model with two compositional inference rules."""
from tempsynth.relations import Atom, RelationalModel, Rule


def build_model() -> RelationalModel:
    transitive_isa = Rule(
        "isa-transitivity",
        premises=(
            Atom("isa", ("$x", "$y")),
            Atom("isa", ("$y", "$z")),
        ),
        conclusion=Atom("isa", ("$x", "$z")),
    )
    inherit_property = Rule(
        "inherit-property",
        premises=(
            Atom("isa", ("$entity", "$kind")),
            Atom("has-property", ("$kind", "$property")),
        ),
        conclusion=Atom("has-property", ("$entity", "$property")),
    )
    return RelationalModel((transitive_isa, inherit_property), name="manual-taxonomy")


if __name__ == "__main__":
    facts, proofs = build_model().infer((
        Atom("isa", ("robin", "bird")),
        Atom("isa", ("bird", "animal")),
        Atom("has-property", ("animal", "breathes")),
    ))
    for fact in facts:
        print(f"{fact.relation}{fact.terms}")
    print(f"derived={len(proofs)}")
