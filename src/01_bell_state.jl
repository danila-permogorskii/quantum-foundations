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

# Part 2: IonQ cloud submisson

using HTTP
using JSON3

println("="^70)
println("PART 2: IonQ CLOUD SUBMISSION")
println("="^70)
println()

# --- 2.1 Read the API key from environment

api_key = get(ENV, "IONQ_API_KEY", "")

if isempty(api_key)
    println("   IONQ_API_KEY not set in environment variables.")
    println("   Skipping cloud submission. Local simulation above is still valid.")
    exit(0)
end

println("   API key found")
println()

# --- 2.2 Define the quantum circuit as JSON

circuit_payload = Dict(
    "name" => "Bell State - Julia Quantum Foundations",
    "shots" => 1024,    # Number of measurements
    "target" => "simulator", # Ideal Simulator
    "input" => Dict(
        "qubits" => 2,  # We use 2 qubits
        "circuit" => [
            # Step 1: Hadamard on qubit 0 - creates superposition
            Dict("gate" => "h", "target" => 0),

            # Step 2: CNOT with qubit 0 as control, qubit 1 as target
            # This creates entanglement
            Dict("gate" => "cnot", "control" => 0, "target" => 1)
        ]
    )
)

println("Circuit to submit")
println(JSON3.write(circuit_payload, allow_inf=true))
println()

# --- 2.3 Submit the job to IonQ ---
#
# We POST to the jobs endpoint with our API key in the Authorisation header

ionq_url = "https://api.ionq.co/v0.3/jobs"

headers = [
    "Authorization" => "apiKey $(api_key)",
    "Content-Type" => "application/json"
]

println("Sumbitting job to IonQ Ideal Simulator...")
println()

response = HTTP.post(ionq_url, headers, JSON3.write(circuit_payload))
job_data = JSON3.read(String(response.body))

job_id = job_data[:id]
job_status = job_data[:status]

println("Jub submitted!")
println("   Job ID: ", job_id)
println("   Status: ", job_status)
println()

# --- 2.4 Poll for results ---
#
# The simulator is fast, but we poll in a loop tobe safe.

results_url = "https://api.ionq.co/v0.3/jobs/$(job_id)/results"
status_url = "https://api.ionq.co/v0.3/jobs/$(job_id)"

println("Waiting for job to complete...")

max_attempts = 30
attempt = 0

while attempt < max_attempts
    global attempt += 1

    status_response = HTTP.get(status_url, headers)
    status_data = JSON3.read(String(status_response.body))
    current_status = String(status_data[:status])

    if current_status == "completed"
        println("Job completed!")
        println()
    elseif current_status == "failed"
        println("Job failed!")
        println(" Error: ", get(status_data, :error, "unknown"))
        exit(1)
    else
        print(" ... status: $(current_status) (attempt $(attempt)/$(max_attempts))\\r")
        sleep(2)
    end
end

# --- 2.5 Retrieve and display results ---

result_response = HTTP.get(results_url, headers)
results = JSON3.read(String(result_response.body))

println("="^70)
println("RESULTS FORM IonQ IDEAL SIMULATOR")
println("="^70)
println()

# IonQ returns results as a dictionary mapping state → probability
#
# The keys are BIG-ENDIAN integers:
#   0 → "00" (both qubits measured 0)
#   1 → "01"
#   2 → "10"
#   3 → "11" (both qubits measured 1)

# Convert integer keys to binary strings for display
for (state_int, probability) in pairs(results)
    # IonQ returns key as strings of integers
    state_num = parse(Int, String(state_int))
    binary_str = string(state_num, base=2, pad=2) # "00", "01", "10", "11"
    bar = "█"^round(Int, probability * 40)
    println("   |$(binary_str)⟩ P = $(round(probability, digits=4)) $(bar)")
end

println()
println("="^70)
println("COMPARISON: LOCAL vs IonQ")
println("="^70)
println()
println("   Local prediction: P(00) = 0.5, P(11) = 0.5")
println()
println("   The IonQ ideal simulator should match exactly.")
println()
println("   Later, with the Aria 1 or Harmony noisy simulators,")
println("   you will see small deviations - that's quantum noise")
println()
