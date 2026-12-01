# Demo narration

The public video uses synthetic English narration with real browser footage.

## Hook

An offline Kinyarwanda voice app, running on one M3 Pro laptop.

The optimized pipeline took about three seconds from audio upload to answer.

## First

Watch a real upload with internet access blocked for the app and both models.

Mbaza transcribes the audio. Gemma then generates a reply from that transcript.

## Second

Clearing the result brings the app back to the upload screen.

The second recording uses the same running process, with both models still loaded.

## Errors

Invalid and silent WAV files get specific error messages.

The user can clear the error and continue.

## Benchmark

The same two clips took about twenty-six minutes each with the reference checkpoint and disk offload.

Four-bit Gemma on Metal completed them in 3.04 and 2.79 seconds.

## Conversion

Local quantization reduced the Gemma weights by 72 percent.

Median generation fell to 1.15 seconds across five fixed prompts, with the same rubric scores.

## Propagation

Speed is only part of the result. Here, speech recognition drops a negation.

Asked to extract the word, Gemma repeats the recognized form. On twenty clips, Mbaza's word error rate was about twenty-three percent.

## Closing

The repository includes the report, raw measurements, and instructions to reproduce both configurations.
