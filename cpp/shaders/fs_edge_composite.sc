$input v_uv

#include <bgfx_shader.sh>

SAMPLER2D(s_texColor,  0);
SAMPLER2D(s_texNormal, 1);
uniform vec4 u_texelSize;

void main()
{
	vec2 texel = u_texelSize.xy;

	vec3 sceneColor = texture2D(s_texColor, v_uv).rgb;

	vec4 ndC = texture2D(s_texNormal, v_uv);
	vec3 nC  = ndC.rgb;
	float dC = ndC.a;

	if (dC <= 0.0)
	{
		gl_FragColor = vec4(sceneColor, 1.0);
		return;
	}

	vec4 ndL = texture2D(s_texNormal, v_uv + vec2(-texel.x, 0.0));
	vec4 ndR = texture2D(s_texNormal, v_uv + vec2( texel.x, 0.0));
	vec4 ndU = texture2D(s_texNormal, v_uv + vec2(0.0, -texel.y));
	vec4 ndD = texture2D(s_texNormal, v_uv + vec2(0.0,  texel.y));

	float nEdge = max(
		max(1.0 - dot(nC, ndL.rgb), 1.0 - dot(nC, ndR.rgb)),
		max(1.0 - dot(nC, ndU.rgb), 1.0 - dot(nC, ndD.rgb))
	);

	float dEdge = max(
		max(abs(dC - ndL.a), abs(dC - ndR.a)),
		max(abs(dC - ndU.a), abs(dC - ndD.a))
	) / dC;

	float edge = max(
		smoothstep(0.15, 0.5, nEdge),
		smoothstep(0.01, 0.05, dEdge)
	);

	vec3 edgeColor = sceneColor * 0.15;
	vec3 result = mix(sceneColor, edgeColor, edge * 0.85);

	gl_FragColor = vec4(result, 1.0);
}
