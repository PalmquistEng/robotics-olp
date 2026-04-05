$input v_ndc

#include <bgfx_shader.sh>

void main()
{
	// Unproject NDC to world-space ray
	vec4 nearPt = mul(u_invViewProj, vec4(v_ndc, 0.0, 1.0));
	vec4 farPt  = mul(u_invViewProj, vec4(v_ndc, 1.0, 1.0));
	nearPt /= nearPt.w;
	farPt  /= farPt.w;

	vec3 rd = farPt.xyz - nearPt.xyz;

	// Discard if ray is parallel to ground (Z-up: ground is Z=0)
	if (abs(rd.z) < 1e-6)
		discard;

	// Intersect Z=0 ground plane
	float t = -nearPt.z / rd.z;
	if (t < 0.0)
		discard;

	vec3 wp = nearPt.xyz + rd * t;
	float camDist = length(wp - nearPt.xyz);

	// Fine grid (1-unit spacing) on XY plane
	vec2 c1  = wp.xy;
	vec2 dv1 = fwidth(c1);
	vec2 g1  = abs(fract(c1 - 0.5) - 0.5) / dv1;
	float fine = 1.0 - min(min(g1.x, g1.y), 1.0);

	// Coarse grid (10-unit spacing)
	vec2 c10  = wp.xy * 0.1;
	vec2 dv10 = fwidth(c10);
	vec2 g10  = abs(fract(c10 - 0.5) - 0.5) / dv10;
	float coarse = 1.0 - min(min(g10.x, g10.y), 1.0);

	// Distance-based fade
	float fadeFine  = 1.0 - smoothstep(15.0, 40.0, camDist);
	float fadeCoarse = 1.0 - smoothstep(60.0, 200.0, camDist);

	float alpha = fine * 0.2 * fadeFine + coarse * 0.4 * fadeCoarse;
	vec3 color = vec3_splat(1.0);

	// Axis highlighting (X axis = red where Y~0, Y axis = green where X~0)
	float awX = max(dv1.y * 1.5, 0.01);
	float awY = max(dv1.x * 1.5, 0.01);
	float axisX = 1.0 - smoothstep(0.0, awX, abs(wp.y));
	float axisY = 1.0 - smoothstep(0.0, awY, abs(wp.x));

	float axisAlpha = max(axisX, axisY) * fadeCoarse;
	if (axisX > axisY)
		color = vec3(0.9, 0.2, 0.2);
	else if (axisY > 0.0)
		color = vec3(0.2, 0.9, 0.2);
	alpha = max(alpha, axisAlpha);

	if (alpha < 0.005)
		discard;

	gl_FragColor = vec4(color, alpha);
}
