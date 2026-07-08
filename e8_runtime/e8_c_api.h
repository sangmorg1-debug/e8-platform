#ifndef E8_C_API_H
#define E8_C_API_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>
#include <stdbool.h>

// Opaque handle for the E8 Runtime FSM Engine
typedef struct e8_engine_t e8_engine_t;

// Loads a compiled .e8c package and returns an engine instance handle.
// Returns NULL on error or invalid signatures/checksums.
e8_engine_t* e8_load(const uint8_t* bytecode, uint64_t size);

// Destroys and deallocates the engine handle instance.
void e8_destroy(e8_engine_t* engine);

// Steps the FSM forward by evaluating transition with equivalence class.
// Returns true on successful state transition, false if rejected.
bool e8_step(e8_engine_t* engine, uint16_t equivalence_class_id);

// Verifies a complete sequence of token IDs statelessly.
// Returns true if accepting, false if rejected.
bool e8_verify(e8_engine_t* engine, const uint32_t* token_ids, uint64_t length);

// Fills the destination array with allowed token IDs in the current active state.
// Returns the number of allowed tokens written.
uint64_t e8_allowed_tokens(e8_engine_t* engine, uint32_t* dest_tokens, uint64_t dest_capacity);

// Returns the JSON metadata string from the loaded package.
// Buffer is owned by the engine handle and remains valid until e8_destroy is called.
const char* e8_metadata(e8_engine_t* engine);

// Returns the engine's current FSM state (as driven by e8_step), or -1 if
// the handle is invalid. Additive entrypoint (see docs/API_FREEZE.md).
int64_t e8_current_state(e8_engine_t* engine);

#ifdef __cplusplus
}
#endif

#endif // E8_C_API_H
