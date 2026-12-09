float situ_tanh(float x) {
    return 1.0f - 2.0f / (exp(2.0f*x) + 1.0f);
}

float majorana_situ(float gate, float up, float gate_in, float gate_out, float up_in, float up_out, float offset) {
    precise float g0 = gate * gate_in + offset;
    precise float u0 = up * up_in + offset;
    const float g1 = situ_tanh(g0);
    const float u1 = situ_tanh(u0);
    precise float g2 = g1 * gate_out + offset;
    precise float u2 = u1 * up_out + offset;
    const float sigmoid = 1.0f / (1.0f + exp(-gate));
    precise float act = g2 * sigmoid;
    precise float out_val = act * u2;
    return out_val;
}
