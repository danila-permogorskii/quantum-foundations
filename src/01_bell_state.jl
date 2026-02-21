# Create a Bell-State on IonQ's Ideal Simulator,
# then verify the results match quantum mechanical predictions.

# Before sending anything to IonQ, we simulate the Bell State locally
# using pure linear algebra. This way you can SEE
# the quantum state vector at every step.

using LinearAlgebra

println("="^70)
println("PART 1: LOCAL BELL STATE SIMULATION")
println("="^70)
println()

# --- 1.1 Define the computational basis state ---

ket_0 = ComplexF64[1, 0] # ground state
ket_1 = ComplexF64[0, 1] # excited state

println("Single qubit basis states")
println("   |0⟩ = ", ket_0)
println("   |1⟩ = ", ket_1)
println("   Inner product ⟨ 0|1 ⟩ = ", dot(ket_0, ket_1), " (ortogonal)")
println()

# --- 1.2 Define the quantum gates ---
#
# Quantum gate ar UNITARY MATRICES.
# A matrix U is unitary if U†U is conjugate transpose.
# This preserves the normalisation of quantum states.

H = (1 / sqrt(2)) * ComplexF64[1 1; 1 -1] # Hadamard gate

println("Hadamard Gate:")
println(" H = ")
display(H)
println()

# Verify unitarity: H†H should equal I
println(" H†H = I? ", isapprox(H' * H, I(2)), " (unitarity check)")
println()

# CNOT gate operates on the 2-qubit space (4-dimensional)
#
# The 2-qubit computational basis is formed by TENSOR PRODUCT
#   |00⟩ = |0⟩ ⊗ |0⟩ = [1,0,0,0]ᵀ
#   |01⟩ = |0⟩ ⊗ |1⟩ = [0,1,0,0]ᵀ
#   |10⟩ = |1⟩ ⊗ |0⟩ = [0,0,1,0]ᵀ
#   |11⟩ = |1⟩ ⊗ |1⟩ = [0,0,0,1]ᵀ

CNOT = ComplexF64[
    1 0 0 0
    0 1 0 0
    0 0 1 0 # |10⟩ → |11⟩ (target flips when control is 1)
    0 0 0 1 # |11⟩ → |10⟩ (target flips when control is 1)
]

println("CNOT gate:")
display(CNOT)
println()
println("   CNOT†̇·CNOT = I? ", isapprox(CNOT' * CNOT, I(4)))
println()

# --- 1.3 Build the initial 2-qubit state ---
#
# Both qubits start in |0⟩, so the initial state is:
#   |ψ₀⟩ = |0⟩ ⊗ |0⟩ = |00⟩ = [1, 0, 0, 0]ᵀ
#
# The tensor product ⊗ is computed using kron() in Julia.

psi_0 = kron(ket_0, ket_1) # |00⟩ - initial state

println("Initial 2-qubit state:")
println("   |ψ₀⟩ = |00⟩ = ", psi_0)
println()

# --- 1.4 Apply the Hadamard gate to qubit 0 ---
#
# We only want H on the FIRST qubit. The second qubit gets the identity I.
# In the tensor product formalism:
#   (H ⊗ I)|00⟩ = H|0⟩ ⊗ I|0⟩ = (1/√2)(|0⟩+|1⟩) ⊗ |0⟩ = (1/√2)(|00⟩ + |10⟩)
#
# Meaning: qubit 0 is now in superposition, qubit 1 is still |0⟩.

H_on_qubit = kron(H, I(2)) # H ⊗ I₂ - Hadamard on first qubit only
psi_1 = H_on_qubit * psi_0 # Apply the gate

println("After Hadamard on qubit 0:")
println("   |ψ₁⟩ = (H⊗I)|ψ₀⟩ = ", round.(psi_1, digits=4))
println("   This is (1/√2)(|00⟩ + |10⟩) - superposition, NOT YET entangled")
println()

# --- 1.5 Apply CNOT ---
#
# CNOT with qubit 0 as control, qubit 1 as target:
#   CNOT · (1/√2)(|00⟩ + |10⟩)
#   = (1/√2)(CNOT|00⟩ + CNOT|10⟩)
#   = (1/√2)(|00⟩ + |11⟩)   ← This is a BELL STATE!
#
# The |10⟩ became |11⟩ because the control qubit was 1,
# so the target qubit was flipped: 0 → 1.
#
# NOW the qubits are ENTANGLED:
# You cannot describe qubit 0 independently of qubit 1.

psi_bell = CNOT * psi_1 # The bell state!

println("After CNOT - THE BELL STATE:")
println("   |Φ+⟩ = ", round.(psi_bell, digits=4))
println()

# --- 1.6 Calculate measurment probabilities ---
#
# The BORN RULE tells us:
#   P(outcome) = |amplitude|²
#
# For our Bell State (1/√2)(|00⟩ + |11⟩):
#   P(00) = |1√2|² = 0.5
#   P(01) = |0|²   = 0.0
#   P(10) = |0|²   = 0.0
#   P(11) = |1√2|² = 0.5

probabilities = abs2.(psi_bell) # |amplitude|² for each basis state
labels = ["00", "01", "10", "11"]

println("Measurement probabilities via Born's rule:")
for (label, prob) in zip(labels, probabilities)
    bar = "█"^round(Int, prob * 40) # Simple text histogram
    println(" P(|$(label)⟩) = $(round(prob, digits=4)) $(bar)")
end
println()
println("   Total probability = ", sum(probabilities), " (must be 1.0)")
println()

# Verify it IS a Bell state: should be (1/√2)(|00⟩ + |11⟩)
expected_bell = (1 / sqrt(2)) * ComplexF64[1, 0, 0, 1]
println("   Matches expected |Φ+⟩? ", isapprox(psi_bell, expected_bell))
println()
