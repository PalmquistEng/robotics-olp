$input v_ndc

#include <bgfx_shader.sh>

SAMPLER2D(s_maskTex, 0);

uniform vec4 u_outlineSel;
uniform vec4 u_outlineHov;
uniform vec4 u_outlineParams;

void main()
{
	vec2 uv = gl_FragCoord.xy * u_viewTexel.xy;
	vec2 step = u_viewTexel.xy * u_outlineParams.x;

	vec4 c = texture2D(s_maskTex, uv);

	float edgeSel = 0.0;
	float edgeHov = 0.0;
	vec4 s;

	s = texture2D(s_maskTex, uv + vec2( step.x, 0.0   )); edgeSel = max(edgeSel, abs(c.r - s.r)); edgeHov = max(edgeHov, abs(c.g - s.g));
	s = texture2D(s_maskTex, uv + vec2(-step.x, 0.0   )); edgeSel = max(edgeSel, abs(c.r - s.r)); edgeHov = max(edgeHov, abs(c.g - s.g));
	s = texture2D(s_maskTex, uv + vec2(0.0,     step.y )); edgeSel = max(edgeSel, abs(c.r - s.r)); edgeHov = max(edgeHov, abs(c.g - s.g));
	s = texture2D(s_maskTex, uv + vec2(0.0,    -step.y )); edgeSel = max(edgeSel, abs(c.r - s.r)); edgeHov = max(edgeHov, abs(c.g - s.g));
	s = texture2D(s_maskTex, uv + vec2( step.x, step.y )); edgeSel = max(edgeSel, abs(c.r - s.r)); edgeHov = max(edgeHov, abs(c.g - s.g));
	s = texture2D(s_maskTex, uv + vec2(-step.x, step.y )); edgeSel = max(edgeSel, abs(c.r - s.r)); edgeHov = max(edgeHov, abs(c.g - s.g));
	s = texture2D(s_maskTex, uv + vec2( step.x,-step.y )); edgeSel = max(edgeSel, abs(c.r - s.r)); edgeHov = max(edgeHov, abs(c.g - s.g));
	s = texture2D(s_maskTex, uv + vec2(-step.x,-step.y )); edgeSel = max(edgeSel, abs(c.r - s.r)); edgeHov = max(edgeHov, abs(c.g - s.g));

	vec3 color = vec3_splat(0.0);
	float alpha = 0.0;

	if (edgeHov > 0.1)
	{
		color = u_outlineHov.rgb;
		alpha = edgeHov;
	}
	if (edgeSel > 0.1)
	{
		color = u_outlineSel.rgb;
		alpha = edgeSel;
	}

	if (alpha < 0.05)
		discard;

	gl_FragColor = vec4(color, alpha);
}
