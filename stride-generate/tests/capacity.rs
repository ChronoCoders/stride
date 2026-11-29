//! The one rule for how many positions a generation may take. See
//! docs/DECISIONS.md entry 4.

use stride_generate::{Capacity, GenerateError, capacity_for};

fn exceeds(r: Result<Capacity, GenerateError>) -> (usize, usize, usize) {
    match r {
        Err(GenerateError::ExceedsContext {
            prompt,
            max_tokens,
            context_length,
        }) => (prompt, max_tokens, context_length),
        other => panic!("expected ExceedsContext, got {other:?}"),
    }
}

#[test]
fn an_exact_fit_is_accepted() {
    assert!(capacity_for(10, 90, 100).is_ok());
}

#[test]
fn one_past_the_limit_is_rejected() {
    assert_eq!(exceeds(capacity_for(10, 91, 100)), (10, 91, 100));
}

#[test]
fn a_prompt_alone_over_the_limit_is_rejected_even_with_no_output() {
    assert_eq!(exceeds(capacity_for(101, 0, 100)), (101, 0, 100));
}

#[test]
fn a_sum_that_overflows_is_rejected() {
    assert_eq!(
        exceeds(capacity_for(2, usize::MAX, 100)),
        (2, usize::MAX, 100)
    );
}

#[test]
fn an_overflow_is_rejected_even_when_the_limit_is_the_largest_usize() {
    // A saturated sum would equal the limit and pass, so only a checked sum
    // refuses this.
    assert_eq!(
        exceeds(capacity_for(1, usize::MAX, usize::MAX)),
        (1, usize::MAX, usize::MAX)
    );
}

#[test]
fn the_error_names_all_three_numbers() {
    let msg = capacity_for(10, 91, 100).expect_err("over").to_string();
    assert_eq!(
        msg,
        "a prompt of 10 tokens plus max_tokens 91 exceeds the model context length 100"
    );
}
